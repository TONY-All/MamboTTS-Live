using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using MamboTTS.Infrastructure.Persistence;
using MamboTTS.Infrastructure.Updates;

namespace MamboTTS.Infrastructure.Logging;

/// <summary>
/// Thread-safe rotating file logger for MamboTTS Live.
/// - Local logs (`app.log` and `core.log`) may include synthesis text under `[TEXT]` markers for local troubleshooting.
/// - Exported ZIP bundles automatically sanitize `[TEXT]` payloads, Windows user paths, and token-like secrets.
/// </summary>
public static partial class AppLogger
{
    private const long MaxFileBytes = 5 * 1024 * 1024; // 5 MB per file
    private const int MaxBackups = 4;                  // app.log + app.log.1..4

    private static readonly object AppLock = new();
    private static readonly object CoreLock = new();

    public static string AppLogPath => Path.Combine(AppPaths.LogsDir, "app.log");
    public static string CoreLogPath => Path.Combine(AppPaths.LogsDir, "core.log");

    /// <summary>
    /// When enabled, writes detailed per-stage synthesis timing traces ([DEBUG] / [VERBOSE]) to app.log and core.log.
    /// Can be toggled live at runtime without restarting the engine.
    /// </summary>
    public static volatile bool VerboseEnabled;

    public static void Info(string category, string message) => WriteLine(AppLock, AppLogPath, "INFO", category, message);
    public static void Debug(string category, string message)
    {
        if (!VerboseEnabled) return;
        WriteLine(AppLock, AppLogPath, "DEBUG", category, message);
    }
    public static void Warn(string category, string message) => WriteLine(AppLock, AppLogPath, "WARN", category, message);
    public static void Error(string category, string message, Exception? ex = null)
    {
        string full = ex == null ? message : $"{message} | {ex.GetType().Name}: {ex.Message}\n{ex.StackTrace}";
        WriteLine(AppLock, AppLogPath, "ERROR", category, full);
    }

    /// <summary>
    /// Logs a synthesis submission with a structured `[TEXT]` tag so local troubleshooting sees the exact text,
    /// while `SanitizeLogContent` reliably strips it on export.
    /// </summary>
    public static void LogSynthesisText(string source, string text)
    {
        string singleLine = (text ?? "").Replace("\r", "\\r").Replace("\n", "\\n");
        WriteLine(AppLock, AppLogPath, "INFO", "Synth", $"source={source} len={singleLine.Length} [TEXT]{singleLine}[/TEXT]");
    }

    public static void WriteCore(string line)
    {
        if (string.IsNullOrWhiteSpace(line)) return;
        WriteLine(CoreLock, CoreLogPath, "CORE", "Backend", line.TrimEnd());
    }

    public static void WriteCoreVerbose(string line)
    {
        if (!VerboseEnabled || string.IsNullOrWhiteSpace(line)) return;
        WriteLine(CoreLock, CoreLogPath, "VERBOSE", "Backend", line.TrimEnd());
    }

    private static void WriteLine(object gate, string path, string level, string category, string message)
    {
        try
        {
            lock (gate)
            {
                RotateIfNeeded(path);
                string ts = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss.fff");
                string formatted = $"[{ts}] [{level}] [{category}] {message}{Environment.NewLine}";
                File.AppendAllText(path, formatted, Encoding.UTF8);
            }
        }
        catch
        {
            // Never crash the app due to logging I/O errors
        }
    }

    private static void RotateIfNeeded(string path)
    {
        if (!File.Exists(path)) return;
        var fi = new FileInfo(path);
        if (fi.Length < MaxFileBytes) return;

        string oldest = $"{path}.{MaxBackups}";
        if (File.Exists(oldest)) File.Delete(oldest);
        for (int i = MaxBackups - 1; i >= 1; i--)
        {
            string src = $"{path}.{i}";
            string dst = $"{path}.{i + 1}";
            if (File.Exists(src)) File.Move(src, dst, overwrite: true);
        }
        File.Move(path, $"{path}.1", overwrite: true);
    }

    /// <summary>
    /// Redacts `[TEXT]...[/TEXT]` message bodies, Windows user profile directories, and token-like secrets.
    /// </summary>
    public static string SanitizeLogContent(string content)
    {
        if (string.IsNullOrEmpty(content)) return content;

        // 1. Redact structured synthesis text payloads
        string s = TextTagRegex().Replace(content, m =>
        {
            int len = m.Groups[1].Value.Length;
            return $"[TEXT]<REDACTED len={len}>[/TEXT]";
        });

        // 2. Redact C:\Users\<username>\ or C:/Users/<username>/
        s = UserPathRegex().Replace(s, m => $"{m.Groups[1].Value}<USER>{m.Groups[3].Value}");

        // 3. Redact current OS username if embedded in other paths
        string user = Environment.UserName;
        if (!string.IsNullOrWhiteSpace(user) && user.Length >= 3)
        {
            s = Regex.Replace(s, $@"([\\/]){Regex.Escape(user)}([\\/])", "$1<USER>$2", RegexOptions.IgnoreCase);
        }

        // 4. Redact bearer / token query or JSON fields
        s = SecretRegex().Replace(s, "$1<REDACTED_SECRET>");

        return s;
    }

    /// <summary>
    /// Exports sanitized copies of all local log files + non-sensitive environment summary into a ZIP archive.
    /// </summary>
    public static void ExportSanitizedLogsZip(string destinationZipPath, string extraEnvSummary = "")
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(destinationZipPath))!);
        if (File.Exists(destinationZipPath)) File.Delete(destinationZipPath);

        using var zip = ZipFile.Open(destinationZipPath, ZipArchiveMode.Create);

        // 1. Add sanitized system_info.txt
        var sb = new StringBuilder();
        sb.AppendLine($"MamboTTS Live Version : v{UpdateCheckerService.CurrentVersionString}");
        sb.AppendLine($"Exported At (UTC)     : {DateTime.UtcNow:yyyy-MM-dd HH:mm:ss}Z");
        sb.AppendLine($"OS                    : {RuntimeInformation.OSDescription} ({RuntimeInformation.OSArchitecture})");
        sb.AppendLine($"Runtime               : {RuntimeInformation.FrameworkDescription}");
        sb.AppendLine($"Mode                  : {(AppPaths.IsPortable ? "Portable" : "Installed")}");
        sb.AppendLine($"CPU Logical Cores     : {Environment.ProcessorCount}");
        if (!string.IsNullOrWhiteSpace(extraEnvSummary))
        {
            sb.AppendLine();
            sb.AppendLine(SanitizeLogContent(extraEnvSummary));
        }
        WriteZipTextEntry(zip, "system_info.txt", sb.ToString());

        // 2. Add sanitized copies of all app.log* and core.log* files
        var logFiles = Directory.Exists(AppPaths.LogsDir)
            ? Directory.GetFiles(AppPaths.LogsDir, "*.log*").OrderBy(f => f).ToArray()
            : Array.Empty<string>();

        foreach (var file in logFiles)
        {
            try
            {
                string raw;
                using (var fs = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
                using (var sr = new StreamReader(fs, Encoding.UTF8))
                {
                    raw = sr.ReadToEnd();
                }
                string sanitized = SanitizeLogContent(raw);
                WriteZipTextEntry(zip, Path.GetFileName(file), sanitized);
            }
            catch (Exception ex)
            {
                WriteZipTextEntry(zip, Path.GetFileName(file) + ".err.txt", $"Failed to read log: {ex.Message}");
            }
        }
    }

    private static void WriteZipTextEntry(ZipArchive zip, string entryName, string content)
    {
        var entry = zip.CreateEntry(entryName, CompressionLevel.Optimal);
        using var es = entry.Open();
        using var sw = new StreamWriter(es, new UTF8Encoding(false));
        sw.Write(content);
    }

    [GeneratedRegex(@"\[TEXT\](.*?)\[/TEXT\]", RegexOptions.Singleline)]
    private static partial Regex TextTagRegex();

    [GeneratedRegex(@"([A-Za-z]:[\\/]Users[\\/])([^\\/\r\n""']+)([\\/])", RegexOptions.IgnoreCase)]
    private static partial Regex UserPathRegex();

    [GeneratedRegex(@"(?i)(Bearer\s+|""?(?:access_?token|token|authorization)""?\s*[:=]\s*""?)([A-Za-z0-9._\-]{8,})")]
    private static partial Regex SecretRegex();
}
