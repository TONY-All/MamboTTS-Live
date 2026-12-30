using System.Diagnostics;
using System.IO.Compression;
using System.Net;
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
    string? PortableSha256Url = null,
    string? ETag = null)
{
    public bool Ok => string.IsNullOrEmpty(Error);
    public bool CanSilentUpgrade(bool isPortable) =>
        isPortable
            ? !string.IsNullOrWhiteSpace(PortableAssetUrl) && !string.IsNullOrWhiteSpace(PortableSha256Url)
            : !string.IsNullOrWhiteSpace(SetupAssetUrl) && !string.IsNullOrWhiteSpace(SetupSha256Url);
}

public static class UpdateCheckerService
{
    private const string ErrorMarkerFileName = "last_update_error.txt";
    private const string CacheFileName = "update_release_cache.json";

    public static string CurrentVersionString
    {
        get
        {
            var v = Assembly.GetEntryAssembly()?.GetName().Version;
            return v != null ? $"{v.Major}.{v.Minor}.{Math.Max(0, v.Build)}" : "1.1.1";
        }
    }

    public static string? ConsumeLastUpdateError(string dataRootDir)
    {
        try
        {
            string path = Path.Combine(dataRootDir, ErrorMarkerFileName);
            if (!File.Exists(path)) return null;
            string msg = File.ReadAllText(path, Encoding.UTF8).Trim();
            File.Delete(path);
            return string.IsNullOrWhiteSpace(msg) ? null : msg;
        }
        catch
        {
            return null;
        }
    }

    public static async Task<UpdateCheckResult> CheckGitHubReleaseAsync(
        string repoSlug,
        string? cachedETag = null,
        string? dataRootDir = null,
        CancellationToken ct = default)
    {
        string cur = CurrentVersionString;
        if (string.IsNullOrWhiteSpace(repoSlug) || !repoSlug.Contains('/'))
        {
            return new UpdateCheckResult(false, cur, cur, "", "", "未配置有效的 GitHub 仓库（格式：owner/repo）");
        }

        string? cachePath = string.IsNullOrWhiteSpace(dataRootDir) ? null : Path.Combine(dataRootDir, CacheFileName);

        try
        {
            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(12) };
            http.DefaultRequestHeaders.UserAgent.Add(new ProductInfoHeaderValue("MamboTTS-Live", cur));
            http.DefaultRequestHeaders.Accept.Add(new MediaTypeWithQualityHeaderValue("application/vnd.github+json"));

            var url = $"https://api.github.com/repos/{repoSlug.Trim().Trim('/')}/releases/latest";
            using var req = new HttpRequestMessage(HttpMethod.Get, url);
            if (!string.IsNullOrWhiteSpace(cachedETag) && cachePath != null && File.Exists(cachePath))
            {
                req.Headers.TryAddWithoutValidation("If-None-Match", cachedETag);
            }

            using var resp = await http.SendAsync(req, ct).ConfigureAwait(false);
            string json;
            string? newETag = resp.Headers.ETag?.Tag ?? cachedETag;

            if (resp.StatusCode == HttpStatusCode.NotModified && cachePath != null && File.Exists(cachePath))
            {
                json = await File.ReadAllTextAsync(cachePath, ct).ConfigureAwait(false);
            }
            else if (resp.StatusCode == HttpStatusCode.Forbidden)
            {
                return new UpdateCheckResult(false, cur, cur, $"https://github.com/{repoSlug.Trim().Trim('/')}/releases", "",
                    "GitHub API 访问频次受限（403 Rate Limit），请稍后再试或直接前往 Releases 页面。");
            }
            else if (!resp.IsSuccessStatusCode)
            {
                return new UpdateCheckResult(false, cur, cur, "", "", $"HTTP {(int)resp.StatusCode}");
            }
            else
            {
                json = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                if (cachePath != null)
                {
                    try { await File.WriteAllTextAsync(cachePath, json, Encoding.UTF8, ct).ConfigureAwait(false); } catch { }
                }
            }

            return ParseReleaseJson(json, cur, newETag);
        }
        catch (Exception ex)
        {
            return new UpdateCheckResult(false, cur, cur, "", "", ex.Message);
        }
    }

    private static UpdateCheckResult ParseReleaseJson(string json, string cur, string? etag)
    {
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
        return new UpdateCheckResult(newer, cur, tag.TrimStart('v', 'V'), htmlUrl, body, null, setupUrl, setupShaUrl, portableUrl, portableShaUrl, etag);
    }

    /// <summary>
    /// Downloads the release asset with mandatory SHA-256 verification and launches a self-cleaning silent upgrader:
    /// - Installed mode: detects write permission (requests UAC RunAs if installed in Program Files), verifies installer exit code, writes error marker on failure.
    /// - Portable mode: atomic directory swap (app_new -> app_old -> app) with automatic rollback on any error.
    /// </summary>
    public static async Task DownloadAndLaunchSilentUpgradeAsync(
        UpdateCheckResult update,
        bool isPortable,
        string? portableRootDir,
        string dataRootDir,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken ct = default)
    {
        string workDir = Path.Combine(Path.GetTempPath(), "MamboTTS-Live-Update");
        Directory.CreateDirectory(workDir);

        string? assetUrl = isPortable ? update.PortableAssetUrl : update.SetupAssetUrl;
        string? shaUrl = isPortable ? update.PortableSha256Url : update.SetupSha256Url;
        if (string.IsNullOrWhiteSpace(assetUrl) || string.IsNullOrWhiteSpace(shaUrl))
        {
            throw new InvalidOperationException("该 Release 未附带完整的安装包或 SHA-256 校验文件，已中止自动升级。");
        }

        progress?.Report(new DownloadProgress(0, $"正在获取 v{update.LatestVersion} SHA-256 校验值..."));
        string expectedSha = await FetchRequiredSha256Async(shaUrl, ct).ConfigureAwait(false);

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
        string errMarkerPath = Path.Combine(dataRootDir, ErrorMarkerFileName);

        if (!isPortable)
        {
            string installDir = Path.GetDirectoryName(relaunchExe) ?? AppContext.BaseDirectory;
            bool needElevation = !CanWriteDirectory(installDir);
            string verbClause = needElevation ? "-Verb RunAs" : "";

            progress?.Report(new DownloadProgress(100, needElevation ? "校验通过，即将请求管理员权限并静默安装..." : "SHA-256 校验通过，正在启动静默安装..."));
            string scriptPath = Path.Combine(workDir, $"apply_setup_{Guid.NewGuid():N}.ps1");
            string script = $@"
$ErrorActionPreference = 'Continue'
try {{ Wait-Process -Id {myPid} -Timeout 20 -ErrorAction SilentlyContinue }} catch {{}}
Get-Process -Name MamboCore,MamboWorker -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 500
try {{
    $p = Start-Process -FilePath '{EscapePs(localFile)}' -ArgumentList '/VERYSILENT','/SUPPRESSMSGBOXES','/NORESTART','/CLOSEAPPLICATIONS','/SP-' {verbClause} -PassThru -Wait
    if ($p.ExitCode -ne 0) {{
        Set-Content -Path '{EscapePs(errMarkerPath)}' -Value ""静默安装返回非零退出码 ($($p.ExitCode))，请手动运行安装包完成升级。"" -Encoding UTF8
    }}
}} catch {{
    Set-Content -Path '{EscapePs(errMarkerPath)}' -Value ""静默安装未能启动（可能取消了 UAC 提权）：$($_.Exception.Message)"" -Encoding UTF8
}}
Start-Sleep -Milliseconds 600
if (Test-Path '{EscapePs(relaunchExe)}') {{
    Start-Process -FilePath '{EscapePs(relaunchExe)}'
}}
Remove-Item -Force '{EscapePs(localFile)}' -ErrorAction SilentlyContinue
Remove-Item -Force $MyInvocation.MyCommand.Path -ErrorAction SilentlyContinue
";
            File.WriteAllText(scriptPath, script, new UTF8Encoding(true));
            LaunchDetachedPowerShell(scriptPath);
        }
        else
        {
            if (string.IsNullOrWhiteSpace(portableRootDir))
                throw new InvalidOperationException("无法确定便携版根目录。");

            progress?.Report(new DownloadProgress(100, "SHA-256 校验通过，正在解压便携版升级包..."));
            string extractDir = Path.Combine(workDir, "extracted_" + Guid.NewGuid().ToString("N"));
            await Task.Run(() => ZipFile.ExtractToDirectory(localFile, extractDir, overwriteFiles: true), ct).ConfigureAwait(false);

            progress?.Report(new DownloadProgress(100, "准备执行原子切换并重启..."));
            string scriptPath = Path.Combine(workDir, $"apply_portable_{Guid.NewGuid():N}.ps1");
            string script = $@"
$ErrorActionPreference = 'Stop'
try {{ Wait-Process -Id {myPid} -Timeout 20 -ErrorAction SilentlyContinue }} catch {{}}
Get-Process -Name MamboTTS,MamboCore,MamboWorker -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 600

$src = '{EscapePs(extractDir)}'
$dst = '{EscapePs(portableRootDir)}'
$dstApp = Join-Path $dst 'app'
$appNew = Join-Path $dst 'app_new'
$appOld = Join-Path $dst 'app_old'
$dstExe = Join-Path $dst 'MamboTTS.exe'
$exeOld = Join-Path $dst 'MamboTTS.exe.old'
$swappedApp = $false
$swappedExe = $false

try {{
    if (Test-Path $appNew) {{ Remove-Item -Recurse -Force $appNew }}
    if (Test-Path $appOld) {{ Remove-Item -Recurse -Force $appOld }}
    if (Test-Path $exeOld) {{ Remove-Item -Force $exeOld }}

    # 1. Stage new app directory on the same volume so Move-Item is atomic
    Copy-Item -Path (Join-Path $src 'app') -Destination $appNew -Recurse -Force

    # 2. Atomic swap app -> app_old, app_new -> app
    if (Test-Path $dstApp) {{ Move-Item -Path $dstApp -Destination $appOld -Force }}
    Move-Item -Path $appNew -Destination $dstApp -Force
    $swappedApp = $true

    # 3. Atomic swap root launcher MamboTTS.exe
    if (Test-Path (Join-Path $src 'MamboTTS.exe')) {{
        if (Test-Path $dstExe) {{ Move-Item -Path $dstExe -Destination $exeOld -Force }}
        Copy-Item -Path (Join-Path $src 'MamboTTS.exe') -Destination $dstExe -Force
        $swappedExe = $true
    }}

    # 4. Success: remove rollback backups
    if (Test-Path $appOld) {{ Remove-Item -Recurse -Force $appOld -ErrorAction SilentlyContinue }}
    if (Test-Path $exeOld) {{ Remove-Item -Force $exeOld -ErrorAction SilentlyContinue }}
}} catch {{
    $errMsg = $_.Exception.Message
    # Automatic rollback on any failure
    try {{
        if ($swappedApp -and (Test-Path $appOld)) {{
            if (Test-Path $dstApp) {{ Remove-Item -Recurse -Force $dstApp -ErrorAction SilentlyContinue }}
            Move-Item -Path $appOld -Destination $dstApp -Force
        }}
        if ($swappedExe -and (Test-Path $exeOld)) {{
            if (Test-Path $dstExe) {{ Remove-Item -Force $dstExe -ErrorAction SilentlyContinue }}
            Move-Item -Path $exeOld -Destination $dstExe -Force
        }}
        if (Test-Path $appNew) {{ Remove-Item -Recurse -Force $appNew -ErrorAction SilentlyContinue }}
    }} catch {{}}
    Set-Content -Path '{EscapePs(errMarkerPath)}' -Value ""便携版更新失败并已自动回滚到原版本：$errMsg"" -Encoding UTF8
}}

if (Test-Path '{EscapePs(relaunchExe)}') {{
    Start-Process -FilePath '{EscapePs(relaunchExe)}'
}}
Remove-Item -Recurse -Force $src -ErrorAction SilentlyContinue
Remove-Item -Force '{EscapePs(localFile)}' -ErrorAction SilentlyContinue
Remove-Item -Force $MyInvocation.MyCommand.Path -ErrorAction SilentlyContinue
";
            File.WriteAllText(scriptPath, script, new UTF8Encoding(true));
            LaunchDetachedPowerShell(scriptPath);
        }
    }

    private static async Task<string> FetchRequiredSha256Async(string shaUrl, CancellationToken ct)
    {
        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(15) };
        http.DefaultRequestHeaders.UserAgent.ParseAdd("MamboTTS-Live/1.0");
        var txt = (await http.GetStringAsync(shaUrl, ct).ConfigureAwait(false)).Trim();
        var token = txt.Split(new[] { ' ', '\t', '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries).FirstOrDefault();
        if (token is not { Length: 64 } || !token.All(c => Uri.IsHexDigit(c)))
        {
            throw new InvalidDataException("远端 .sha256 校验文件格式无效，已中止升级。");
        }
        return token;
    }

    private static bool CanWriteDirectory(string dir)
    {
        try
        {
            string probe = Path.Combine(dir, $".mambo_write_probe_{Guid.NewGuid():N}");
            using (File.Create(probe)) { }
            File.Delete(probe);
            return true;
        }
        catch
        {
            return false;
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
