using System.Diagnostics;
using System.IO.Compression;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text.Json;

namespace MamboTTS.Infrastructure.Updates;

public sealed record DownloadProgress(double Percent, string StatusText);

public static class ResourceDownloaderService
{
    public const string ModelScopeManifestUrl =
        "https://www.modelscope.cn/models/tonyall/MamboTTS-Live-Models/resolve/master/resource_manifest.json";

    public const string HfMirrorManifestUrl =
        "https://hf-mirror.com/tony-all/MamboTTS-Live-Models/resolve/main/resource_manifest.json";

    public const string HuggingFaceManifestUrl =
        "https://huggingface.co/tony-all/MamboTTS-Live-Models/resolve/main/resource_manifest.json";

    private static readonly (string Package, string? PinnedVersion)[] OfficialRuntimeWheels =
    {
        ("onnxruntime-gpu", "1.19.2"),
        ("nvidia-cuda-runtime-cu12", null),
        ("nvidia-cublas-cu12", null),
        ("nvidia-cudnn-cu12", null),
        ("nvidia-cufft-cu12", null),
        ("nvidia-curand-cu12", null),
    };

    public static double GetAvailableDiskSpaceGb(string path)
    {
        try
        {
            var root = Path.GetPathRoot(Path.GetFullPath(path));
            if (string.IsNullOrEmpty(root)) return -1;
            var di = new DriveInfo(root);
            return di.AvailableFreeSpace / 1073741824.0;
        }
        catch
        {
            return -1;
        }
    }

    public static async Task<string> ComputeSha256Async(string filePath, CancellationToken ct = default)
    {
        using var sha = SHA256.Create();
        await using var fs = File.OpenRead(filePath);
        var hash = await sha.ComputeHashAsync(fs, ct).ConfigureAwait(false);
        return Convert.ToHexString(hash);
    }

    /// <summary>
    /// Resumable multi-mirror HTTP download with .part temp file, speed reporting, and SHA-256 verification.
    /// Keeps .part intact on transient network errors or user cancellation so next run resumes cleanly.
    /// </summary>
    public static async Task DownloadFileWithResumeAsync(
        IReadOnlyList<string> mirrorUrls,
        string partPath,
        string? expectedSha256,
        string label,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken ct = default)
    {
        if (mirrorUrls.Count == 0) throw new ArgumentException("At least one download URL is required.", nameof(mirrorUrls));
        Directory.CreateDirectory(Path.GetDirectoryName(partPath)!);

        // If .part already exists and matches expected SHA-256, skip network completely!
        if (!string.IsNullOrWhiteSpace(expectedSha256) && File.Exists(partPath))
        {
            progress?.Report(new DownloadProgress(100, $"[{label}] 检测到已有缓存，正在校验 SHA-256..."));
            string existingSha = await ComputeSha256Async(partPath, ct).ConfigureAwait(false);
            if (existingSha.Equals(expectedSha256.Trim(), StringComparison.OrdinalIgnoreCase))
            {
                progress?.Report(new DownloadProgress(100, $"[{label}] 缓存校验通过，跳过下载"));
                return;
            }
        }

        Exception? lastErr = null;
        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(30) };
        http.DefaultRequestHeaders.UserAgent.ParseAdd("MamboTTS-Live/1.0");

        for (int idx = 0; idx < mirrorUrls.Count; idx++)
        {
            ct.ThrowIfCancellationRequested();
            string url = mirrorUrls[idx];
            string host = Uri.TryCreate(url, UriKind.Absolute, out var u) ? u.Host : url;
            try
            {
                long existingLen = File.Exists(partPath) ? new FileInfo(partPath).Length : 0;
                using var req = new HttpRequestMessage(HttpMethod.Get, url);
                if (existingLen > 0)
                {
                    req.Headers.Range = new RangeHeaderValue(existingLen, null);
                }

                progress?.Report(new DownloadProgress(0, $"[{label}] 正在连接 {host}（镜像 {idx + 1}/{mirrorUrls.Count}）..."));
                using var resp = await http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);

                // If server says 416 (range beyond EOF), file may already be complete or stale -> check SHA or reset
                if (resp.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable && existingLen > 0)
                {
                    if (!string.IsNullOrWhiteSpace(expectedSha256))
                    {
                        string sha = await ComputeSha256Async(partPath, ct).ConfigureAwait(false);
                        if (sha.Equals(expectedSha256.Trim(), StringComparison.OrdinalIgnoreCase))
                            return;
                    }
                    File.Delete(partPath);
                    existingLen = 0;
                    idx--; // retry same mirror from 0
                    continue;
                }

                resp.EnsureSuccessStatusCode();

                bool append = resp.StatusCode == HttpStatusCode.PartialContent && existingLen > 0;
                long total = -1;
                if (append && resp.Content.Headers.ContentRange?.Length is long crLen)
                {
                    total = crLen;
                }
                else if (resp.Content.Headers.ContentLength is long cl)
                {
                    total = append ? existingLen + cl : cl;
                }

                long written = append ? existingLen : 0;
                var fileMode = append ? FileMode.Append : FileMode.Create;

                await using (var src = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false))
                await using (var dst = new FileStream(partPath, fileMode, FileAccess.Write, FileShare.None, 81920, useAsync: true))
                {
                    var buf = new byte[81920];
                    var sw = Stopwatch.StartNew();
                    long bytesSinceTick = 0;
                    double speedMb = 0;
                    int n;
                    while ((n = await src.ReadAsync(buf, ct).ConfigureAwait(false)) > 0)
                    {
                        await dst.WriteAsync(buf.AsMemory(0, n), ct).ConfigureAwait(false);
                        written += n;
                        bytesSinceTick += n;

                        if (sw.ElapsedMilliseconds >= 250)
                        {
                            speedMb = (bytesSinceTick / 1048576.0) / Math.Max(0.05, sw.Elapsed.TotalSeconds);
                            bytesSinceTick = 0;
                            sw.Restart();
                            ReportProgress(progress, label, host, written, total, speedMb);
                        }
                    }
                    ReportProgress(progress, label, host, written, total, speedMb);
                }

                if (!string.IsNullOrWhiteSpace(expectedSha256))
                {
                    progress?.Report(new DownloadProgress(100, $"[{label}] 正在校验 SHA-256..."));
                    string actual = await ComputeSha256Async(partPath, ct).ConfigureAwait(false);
                    if (!actual.Equals(expectedSha256.Trim(), StringComparison.OrdinalIgnoreCase))
                    {
                        try { File.Delete(partPath); } catch { }
                        throw new InvalidDataException($"[{label}] SHA-256 校验失败：期望 {expectedSha256}，实际 {actual}");
                    }
                }
                return; // success!
            }
            catch (OperationCanceledException)
            {
                throw; // preserve .part for future resume
            }
            catch (Exception ex)
            {
                lastErr = ex;
                progress?.Report(new DownloadProgress(0, $"[{label}] {host} 失败（{ex.Message}），尝试切换备用源..."));
            }
        }

        throw new IOException($"[{label}] 所有下载镜像均失败：{lastErr?.Message}", lastErr);
    }

    private static void ReportProgress(IProgress<DownloadProgress>? progress, string label, string host, long written, long total, double speedMb)
    {
        if (progress == null) return;
        string spd = speedMb > 0.01 ? $" · {speedMb:F1} MB/s" : "";
        if (total > 0)
        {
            double pct = Math.Clamp(written * 100.0 / total, 0, 100);
            progress.Report(new DownloadProgress(pct, $"[{label}] {written / 1048576.0:F1} / {total / 1048576.0:F1} MB ({pct:F0}%){spd} · {host}"));
        }
        else
        {
            progress.Report(new DownloadProgress(0, $"[{label}] 已下载 {written / 1048576.0:F1} MB{spd} · {host}"));
        }
    }

    public static async Task DownloadAndExtractZipAsync(
        IReadOnlyList<string> mirrorUrls,
        string? expectedSha256,
        string targetDir,
        string label,
        string cacheFileName,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken ct = default)
    {
        Directory.CreateDirectory(targetDir);
        string partPath = Path.Combine(targetDir, cacheFileName + ".part");
        await DownloadFileWithResumeAsync(mirrorUrls, partPath, expectedSha256, label, progress, ct).ConfigureAwait(false);

        progress?.Report(new DownloadProgress(100, $"[{label}] 正在解压到 {targetDir} ..."));
        await Task.Run(() => ZipFile.ExtractToDirectory(partPath, targetDir, overwriteFiles: true), ct).ConfigureAwait(false);
        try { File.Delete(partPath); } catch { }
        progress?.Report(new DownloadProgress(100, $"[{label}] 下载与解压完成"));
    }

    public static async Task DownloadAndExtractZipAsync(
        string zipUrl,
        string? expectedSha256,
        string targetDir,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken ct = default)
    {
        await DownloadAndExtractZipAsync(new[] { zipUrl }, expectedSha256, targetDir, "资源包", "package.zip", progress, ct).ConfigureAwait(false);
    }

    /// <summary>
    /// Downloads missing resources from a Phase-1 split or legacy resource_manifest.json,
    /// and automatically fetches official ORT 1.19.2 GPU + NVIDIA CUDA 12 / cuDNN 9 DLLs from PyPI mirrors when runtime is needed.
    /// </summary>
    public static async Task DownloadFromManifestAsync(
        string manifestUrl,
        string voiceModelTargetDir,
        string runtimeTargetDir,
        bool needModel,
        bool needRuntime,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken ct = default)
    {
        double freeGb = GetAvailableDiskSpaceGb(voiceModelTargetDir);
        if (freeGb >= 0 && freeGb < 4.5 && (needModel || needRuntime))
        {
            throw new IOException($"目标磁盘可用空间不足（当前仅剩 {freeGb:F1} GB，建议至少预留 5 GB）。");
        }

        if (needModel)
        {
            string json = await FetchManifestJsonWithFallbackAsync(manifestUrl, progress, ct).ConfigureAwait(false);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;

            // Phase-1 split layout: shared_base -> sibling ../../shared-v4 (or <modelsRoot>/shared-v4)
            if (root.TryGetProperty("shared_base", out var sb))
            {
                string sharedDir = ResolveSharedDirForVoice(voiceModelTargetDir);
                var urls = ExtractMirrors(sb);
                string sha = sb.TryGetProperty("sha256", out var s) ? (s.GetString() ?? "") : "";
                if (!File.Exists(Path.Combine(sharedDir, "roberta.onnx")) ||
                    !File.Exists(Path.Combine(sharedDir, "sovits_encp.onnx")) ||
                    !File.Exists(Path.Combine(sharedDir, "hifigan.onnx")))
                {
                    await DownloadAndExtractZipAsync(urls, sha, sharedDir, "共享基模 shared-v4", "mambotts-shared-v4.zip", progress, ct).ConfigureAwait(false);
                }
            }

            if (root.TryGetProperty("model_pack", out var mp))
            {
                var urls = ExtractMirrors(mp);
                string sha = mp.TryGetProperty("sha256", out var s) ? (s.GetString() ?? "") : "";
                await DownloadAndExtractZipAsync(urls, sha, voiceModelTargetDir, "曼波角色包", "mambotts-voice-manbo-v4.zip", progress, ct).ConfigureAwait(false);
            }

            if (needRuntime && root.TryGetProperty("runtime", out var rt))
            {
                var urls = ExtractMirrors(rt);
                if (urls.Count > 0 && !urls[0].Contains("example.com", StringComparison.OrdinalIgnoreCase))
                {
                    string sha = rt.TryGetProperty("sha256", out var s) ? (s.GetString() ?? "") : "";
                    await DownloadAndExtractZipAsync(urls, sha, runtimeTargetDir, "CUDA 运行库", "mambotts-runtime.zip", progress, ct).ConfigureAwait(false);
                    needRuntime = false;
                }
            }
        }

        if (needRuntime)
        {
            await DownloadOfficialRuntimeFromPyPiAsync(runtimeTargetDir, progress, ct).ConfigureAwait(false);
        }

        progress?.Report(new DownloadProgress(100, "全部缺失资源已下载并校验完成！"));
    }

    /// <summary>
    /// Automatically downloads official ORT 1.19.2 GPU + NVIDIA CUDA 12 / cuDNN 9 Windows wheels
    /// (Tsinghua PyPI mirror first, official files.pythonhosted.org fallback), verifies SHA-256,
    /// and extracts all *.dll files flat into runtimeTargetDir. Zero self-hosting required!
    /// </summary>
    public static async Task DownloadOfficialRuntimeFromPyPiAsync(
        string runtimeTargetDir,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken ct = default)
    {
        Directory.CreateDirectory(runtimeTargetDir);
        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(25) };
        http.DefaultRequestHeaders.UserAgent.ParseAdd("MamboTTS-Live/1.0");

        for (int i = 0; i < OfficialRuntimeWheels.Length; i++)
        {
            ct.ThrowIfCancellationRequested();
            var (pkg, pinned) = OfficialRuntimeWheels[i];
            string label = $"运行库 {i + 1}/{OfficialRuntimeWheels.Length} · {pkg}";
            progress?.Report(new DownloadProgress(0, $"[{label}] 正在查询官方 PyPI 元数据..."));

            var (filename, officialUrl, sha256) = await ResolveWindowsWheelFromPyPiAsync(http, pkg, pinned, ct).ConfigureAwait(false);
            var mirrors = new List<string>();
            if (officialUrl.StartsWith("https://files.pythonhosted.org/packages/", StringComparison.OrdinalIgnoreCase))
            {
                mirrors.Add("https://mirrors.tuna.tsinghua.edu.cn/pypi/web/packages/" + officialUrl["https://files.pythonhosted.org/packages/".Length..]);
            }
            mirrors.Add(officialUrl);

            string partPath = Path.Combine(runtimeTargetDir, filename + ".part");
            await DownloadFileWithResumeAsync(mirrors, partPath, sha256, label, progress, ct).ConfigureAwait(false);

            progress?.Report(new DownloadProgress(100, $"[{label}] 正在提取 DLL..."));
            await Task.Run(() => ExtractDllsFromWheel(partPath, runtimeTargetDir), ct).ConfigureAwait(false);
            try { File.Delete(partPath); } catch { }
        }
    }

    private static async Task<(string Filename, string Url, string Sha256)> ResolveWindowsWheelFromPyPiAsync(
        HttpClient http, string package, string? pinnedVersion, CancellationToken ct)
    {
        string metaUrl = string.IsNullOrEmpty(pinnedVersion)
            ? $"https://pypi.org/pypi/{package}/json"
            : $"https://pypi.org/pypi/{package}/{pinnedVersion}/json";
        string json = await http.GetStringAsync(metaUrl, ct).ConfigureAwait(false);
        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;

        if (root.TryGetProperty("urls", out var urls) && TryPickWinWheel(urls, out var found))
            return found;

        if (root.TryGetProperty("releases", out var releases))
        {
            var versions = releases.EnumerateObject()
                .Select(p => p.Name)
                .OrderByDescending(v => ParseSortableVersion(v))
                .ToList();
            foreach (var v in versions)
            {
                if (TryPickWinWheel(releases.GetProperty(v), out found))
                    return found;
            }
        }
        throw new InvalidOperationException($"未在 PyPI 找到 {package} 的 win_amd64 wheel 包。");
    }

    private static bool TryPickWinWheel(JsonElement array, out (string Filename, string Url, string Sha256) result)
    {
        result = default;
        if (array.ValueKind != JsonValueKind.Array) return false;
        foreach (var item in array.EnumerateArray())
        {
            string fn = item.TryGetProperty("filename", out var f) ? (f.GetString() ?? "") : "";
            if (!fn.EndsWith("win_amd64.whl", StringComparison.OrdinalIgnoreCase)) continue;
            string url = item.TryGetProperty("url", out var u) ? (u.GetString() ?? "") : "";
            string sha = item.TryGetProperty("digests", out var d) && d.TryGetProperty("sha256", out var s) ? (s.GetString() ?? "") : "";
            if (!string.IsNullOrEmpty(url))
            {
                result = (fn, url, sha);
                return true;
            }
        }
        return false;
    }

    private static Version ParseSortableVersion(string v)
    {
        var parts = v.Split('.', '-').Take(4).Select(p => int.TryParse(p, out var n) ? n : 0).ToArray();
        return new Version(
            parts.Length > 0 ? parts[0] : 0,
            parts.Length > 1 ? parts[1] : 0,
            parts.Length > 2 ? parts[2] : 0,
            parts.Length > 3 ? parts[3] : 0);
    }

    private static void ExtractDllsFromWheel(string wheelPath, string targetDir)
    {
        using var zip = ZipFile.OpenRead(wheelPath);
        foreach (var entry in zip.Entries)
        {
            if (!entry.Name.EndsWith(".dll", StringComparison.OrdinalIgnoreCase)) continue;
            string dst = Path.Combine(targetDir, entry.Name);
            entry.ExtractToFile(dst, overwrite: true);
        }
    }

    private static async Task<string> FetchManifestJsonWithFallbackAsync(string primaryUrl, IProgress<DownloadProgress>? progress, CancellationToken ct)
    {
        var candidates = new List<string>();
        if (!string.IsNullOrWhiteSpace(primaryUrl)) candidates.Add(primaryUrl.Trim());
        foreach (var fb in new[] { ModelScopeManifestUrl, HfMirrorManifestUrl, HuggingFaceManifestUrl })
        {
            if (!candidates.Contains(fb, StringComparer.OrdinalIgnoreCase)) candidates.Add(fb);
        }

        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(20) };
        http.DefaultRequestHeaders.UserAgent.ParseAdd("MamboTTS-Live/1.0");
        Exception? last = null;
        foreach (var url in candidates)
        {
            try
            {
                progress?.Report(new DownloadProgress(0, $"正在读取资源清单：{url}"));
                return await http.GetStringAsync(url, ct).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                last = ex;
            }
        }
        throw new IOException($"无法读取资源清单 JSON：{last?.Message}", last);
    }

    private static List<string> ExtractMirrors(JsonElement elem)
    {
        var list = new List<string>();
        if (elem.TryGetProperty("mirrors", out var m) && m.ValueKind == JsonValueKind.Array)
        {
            foreach (var item in m.EnumerateArray())
            {
                var s = item.GetString();
                if (!string.IsNullOrWhiteSpace(s)) list.Add(s.Trim());
            }
        }
        if (elem.TryGetProperty("url", out var u))
        {
            var s = u.GetString();
            if (!string.IsNullOrWhiteSpace(s) && !list.Contains(s.Trim(), StringComparer.OrdinalIgnoreCase))
                list.Insert(0, s.Trim());
        }
        return list;
    }

    public static string ResolveSharedDirForVoice(string voiceDir)
    {
        var full = Path.GetFullPath(voiceDir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
        var parent = Directory.GetParent(full);
        if (parent != null && parent.Name.Equals("voices", StringComparison.OrdinalIgnoreCase) && parent.Parent != null)
        {
            return Path.Combine(parent.Parent.FullName, "shared-v4");
        }
        return Path.Combine(parent?.FullName ?? full, "shared-v4");
    }
}
