using System.Diagnostics;
using System.IO.Compression;
using System.Net.Http.Headers;
using System.Reflection;
using System.Text;
using System.Text.Json;

namespace MamboTTS.Infrastructure.Updates;

public sealed record UpdateCheckResult(
    bool HasUpdate,
    string CurrentVersion,
    string LatestVersion,
    string ReleaseUrl,
    string ReleaseNotes,
    string? Error,
    string? SetupAssetUrl = null,
    string? SetupSha256Url = null,
    string? PortableAssetUrl = null,
    string? PortableSha256Url = null)
{
    public bool Ok => string.IsNullOrEmpty(Error);
    public bool CanSilentUpgrade(bool isPortable) =>
        isPortable ? !string.IsNullOrWhiteSpace(PortableAssetUrl) : !string.IsNullOrWhiteSpace(SetupAssetUrl);
}

public static class UpdateCheckerService
{
    public static string CurrentVersionString
    {
        get
        {
            var v = Assembly.GetEntryAssembly()?.GetName().Version;
            return v != null ? $"{v.Major}.{v.Minor}.{Math.Max(0, v.Build)}" : "1.0.0";
        }
    }

    public static async Task<UpdateCheckResult> CheckGitHubReleaseAsync(string repoSlug, CancellationToken ct = default)
    {
        string cur = CurrentVersionString;
        if (string.IsNullOrWhiteSpace(repoSlug) || !repoSlug.Contains('/'))
        {
            return new UpdateCheckResult(false, cur, cur, "", "", "未配置有效的 GitHub 仓库（格式：owner/repo）");
        }

        try
        {
            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(10) };
            http.DefaultRequestHeaders.UserAgent.Add(new ProductInfoHeaderValue("MamboTTS-Live", cur));
            http.DefaultRequestHeaders.Accept.Add(new MediaTypeWithQualityHeaderValue("application/vnd.github+json"));

            var url = $"https://api.github.com/repos/{repoSlug.Trim().Trim('/')}/releases/latest";
            using var resp = await http.GetAsync(url, ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode)
            {
                return new UpdateCheckResult(false, cur, cur, "", "", $"HTTP {(int)resp.StatusCode}");
            }

            var json = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            string tag = root.TryGetProperty("tag_name", out var t) ? (t.GetString() ?? "") : "";
            string htmlUrl = root.TryGetProperty("html_url", out var u) ? (u.GetString() ?? "") : "";
            string body = root.TryGetProperty("body", out var b) ? (b.GetString() ?? "") : "";

            string? setupUrl = null, setupShaUrl = null, portableUrl = null, portableShaUrl = null;
            if (root.TryGetProperty("assets", out var assets) && assets.ValueKind == JsonValueKind.Array)
            {
                foreach (var a in assets.EnumerateArray())
                {
                    string name = a.TryGetProperty("name", out var n) ? (n.GetString() ?? "") : "";
                    string dl = a.TryGetProperty("browser_download_url", out var d) ? (d.GetString() ?? "") : "";
                    if (string.IsNullOrWhiteSpace(dl)) continue;

                    if (name.EndsWith("-setup.exe", StringComparison.OrdinalIgnoreCase)) setupUrl = dl;
                    else if (name.EndsWith("-setup.exe.sha256", StringComparison.OrdinalIgnoreCase)) setupShaUrl = dl;
                    else if (name.EndsWith("-portable.zip", StringComparison.OrdinalIgnoreCase)) portableUrl = dl;
                    else if (name.EndsWith("-portable.zip.sha256", StringComparison.OrdinalIgnoreCase)) portableShaUrl = dl;
                }
            }

            bool newer = IsNewerVersion(cur, tag);
            return new UpdateCheckResult(newer, cur, tag.TrimStart('v', 'V'), htmlUrl, body, null, setupUrl, setupShaUrl, portableUrl, portableShaUrl);
        }
        catch (Exception ex)
        {
            return new UpdateCheckResult(false, cur, cur, "", "", ex.Message);
        }
    }

    /// <summary>
    /// Downloads the release asset (setup.exe for installed mode, portable.zip for portable mode),
    /// verifies optional SHA-256, and spawns a detached silent upgrader that waits for this process
    /// to exit, applies the update silently, and relaunches MamboTTS Live.
    /// Caller should exit the application immediately after this method returns.
    /// </summary>
    public static async Task DownloadAndLaunchSilentUpgradeAsync(
        UpdateCheckResult update,
        bool isPortable,
        string? portableRootDir,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken ct = default)
    {
        string workDir = Path.Combine(Path.GetTempPath(), "MamboTTS-Live-Update");
        Directory.CreateDirectory(workDir);

        string? assetUrl = isPortable ? update.PortableAssetUrl : update.SetupAssetUrl;
        string? shaUrl = isPortable ? update.PortableSha256Url : update.SetupSha256Url;
        if (string.IsNullOrWhiteSpace(assetUrl))
        {
            throw new InvalidOperationException("该 Release 未附带适配当前模式的升级包。");
        }

        string? expectedSha = await TryFetchExpectedSha256Async(shaUrl, ct).ConfigureAwait(false);
        string fileName = isPortable ? $"MamboTTS-Live-v{update.LatestVersion}-portable.zip" : $"MamboTTS-Live-v{update.LatestVersion}-setup.exe";
        string localFile = Path.Combine(workDir, fileName);

        progress?.Report(new DownloadProgress(0, $"正在下载新版本 v{update.LatestVersion}..."));
        await ResourceDownloaderService.DownloadFileWithResumeAsync(
            new[] { assetUrl },
            localFile,
            expectedSha,
            $"升级包 v{update.LatestVersion}",
            onBytesUpdated: (w, t) =>
            {
                double pct = t > 0 ? Math.Clamp(w * 100.0 / t, 0, 100) : 0;
                string txt = t > 0
                    ? $"正在下载 v{update.LatestVersion}：{w / 1048576.0:F1} / {t / 1048576.0:F1} MB ({pct:F0}%)"
                    : $"正在下载 v{update.LatestVersion}：{w / 1048576.0:F1} MB";
                progress?.Report(new DownloadProgress(pct, txt));
            },
            ct: ct).ConfigureAwait(false);

        int myPid = Environment.ProcessId;
        string relaunchExe = ResolveRelaunchExe(isPortable, portableRootDir);

        if (!isPortable)
        {
            progress?.Report(new DownloadProgress(100, "下载与校验完成，正在启动静默安装..."));
            string scriptPath = Path.Combine(workDir, "apply_setup_update.ps1");
            string script = $@"
$ErrorActionPreference = 'SilentlyContinue'
try {{ Wait-Process -Id {myPid} -Timeout 15 }} catch {{}}
Start-Sleep -Milliseconds 500
$p = Start-Process -FilePath '{EscapePs(localFile)}' -ArgumentList '/VERYSILENT','/SUPPRESSMSGBOXES','/NORESTART','/CLOSEAPPLICATIONS','/SP-' -PassThru -Wait
Start-Sleep -Milliseconds 600
if (Test-Path '{EscapePs(relaunchExe)}') {{
    Start-Process -FilePath '{EscapePs(relaunchExe)}'
}}
Remove-Item -Force '{EscapePs(localFile)}' -ErrorAction SilentlyContinue
";
            File.WriteAllText(scriptPath, script, new UTF8Encoding(true));
            LaunchDetachedPowerShell(scriptPath);
        }
        else
        {
            if (string.IsNullOrWhiteSpace(portableRootDir))
                throw new InvalidOperationException("无法确定便携版根目录。");

            progress?.Report(new DownloadProgress(100, "正在解压便携版升级包..."));
            string extractDir = Path.Combine(workDir, "extracted");
            if (Directory.Exists(extractDir)) Directory.Delete(extractDir, recursive: true);
            await Task.Run(() => ZipFile.ExtractToDirectory(localFile, extractDir, overwriteFiles: true), ct).ConfigureAwait(false);

            progress?.Report(new DownloadProgress(100, "准备替换程序文件并重启..."));
            string scriptPath = Path.Combine(workDir, "apply_portable_update.ps1");
            string script = $@"
$ErrorActionPreference = 'SilentlyContinue'
try {{ Wait-Process -Id {myPid} -Timeout 15 }} catch {{}}
Get-Process -Name MamboTTS,MamboCore,MamboWorker -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 600
$src = '{EscapePs(extractDir)}'
$dst = '{EscapePs(portableRootDir)}'
if (Test-Path (Join-Path $src 'MamboTTS.exe')) {{
    Copy-Item -Path (Join-Path $src 'MamboTTS.exe') -Destination (Join-Path $dst 'MamboTTS.exe') -Force
}}
if (Test-Path (Join-Path $src 'app')) {{
    $dstApp = Join-Path $dst 'app'
    if (Test-Path $dstApp) {{ Remove-Item -Recurse -Force $dstApp }}
    Copy-Item -Path (Join-Path $src 'app') -Destination $dstApp -Recurse -Force
}}
if (Test-Path '{EscapePs(relaunchExe)}') {{
    Start-Process -FilePath '{EscapePs(relaunchExe)}'
}}
Remove-Item -Recurse -Force $src -ErrorAction SilentlyContinue
Remove-Item -Force '{EscapePs(localFile)}' -ErrorAction SilentlyContinue
";
            File.WriteAllText(scriptPath, script, new UTF8Encoding(true));
            LaunchDetachedPowerShell(scriptPath);
        }
    }

    private static async Task<string?> TryFetchExpectedSha256Async(string? shaUrl, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(shaUrl)) return null;
        try
        {
            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(10) };
            http.DefaultRequestHeaders.UserAgent.ParseAdd("MamboTTS-Live/1.0");
            var txt = (await http.GetStringAsync(shaUrl, ct).ConfigureAwait(false)).Trim();
            var token = txt.Split(new[] { ' ', '\t', '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries).FirstOrDefault();
            return token is { Length: 64 } ? token : null;
        }
        catch
        {
            return null;
        }
    }

    private static string ResolveRelaunchExe(bool isPortable, string? portableRootDir)
    {
        if (isPortable && !string.IsNullOrWhiteSpace(portableRootDir))
        {
            var rootLauncher = Path.Combine(portableRootDir, "MamboTTS.exe");
            if (File.Exists(rootLauncher)) return rootLauncher;
        }
        var baseDir = AppContext.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        var parent = Directory.GetParent(baseDir);
        if (parent != null && Path.GetFileName(baseDir).Equals("app", StringComparison.OrdinalIgnoreCase))
        {
            var launcher = Path.Combine(parent.FullName, "MamboTTS.exe");
            if (File.Exists(launcher)) return launcher;
        }
        return Environment.ProcessPath ?? Path.Combine(AppContext.BaseDirectory, "MamboTTS.exe");
    }

    private static void LaunchDetachedPowerShell(string scriptPath)
    {
        var psi = new ProcessStartInfo
        {
            FileName = "powershell.exe",
            Arguments = $"-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File \"{scriptPath}\"",
            UseShellExecute = false,
            CreateNoWindow = true
        };
        Process.Start(psi);
    }

    private static string EscapePs(string s) => s.Replace("'", "''");

    public static bool IsNewerVersion(string current, string latestTag)
    {
        var c = ParseSemVer(current);
        var l = ParseSemVer(latestTag);
        return l > c;
    }

    private static Version ParseSemVer(string raw)
    {
        var clean = raw.Trim().TrimStart('v', 'V').Split('-')[0];
        var parts = clean.Split('.');
        int maj = parts.Length > 0 && int.TryParse(parts[0], out var a) ? a : 0;
        int min = parts.Length > 1 && int.TryParse(parts[1], out var b) ? b : 0;
        int pat = parts.Length > 2 && int.TryParse(parts[2], out var c) ? c : 0;
        return new Version(maj, min, pat);
    }
}
