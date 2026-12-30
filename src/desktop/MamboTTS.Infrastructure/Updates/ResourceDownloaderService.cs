using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO.Compression;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace MamboTTS.Infrastructure.Updates;

public sealed record DownloadProgress(double Percent, string StatusText);

public sealed record MirrorProbeResult(string Id, string Label, string Url, int LatencyMs, bool Reachable);

public sealed record PyPiMirrorInfo(string Id, string Label, string SimpleBaseUrl, string PackagesBaseUrl);

public enum RuntimeMirrorMode
{
    ChinaTunaFirst = 0,
    GlobalPyPiFirst = 1
}

public enum RuntimePackageFlavor
{
    CudaGpu = 0, // onnxruntime-gpu 1.19.2 + NVIDIA CUDA 12 / cuDNN 9 DLLs (~1.6 GB)
    CpuOnly = 1  // onnxruntime 1.19.2 CPU only (~12 MB, works without NVIDIA GPU)
}

public static class ResourceDownloaderService
{
    public const string ModelScopeManifestUrl =
        "https://www.modelscope.cn/models/tonyall/MamboTTS-Live-Models/resolve/master/resource_manifest.json";

    public const string HfMirrorManifestUrl =
        "https://hf-mirror.com/tony-all/MamboTTS-Live-Models/resolve/main/resource_manifest.json";

    public const string HuggingFaceManifestUrl =
        "https://huggingface.co/tony-all/MamboTTS-Live-Models/resolve/main/resource_manifest.json";

    public static readonly IReadOnlyList<PyPiMirrorInfo> PyPiMirrors = new[]
    {
        new PyPiMirrorInfo("tuna", "清华 TUNA", "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple/", "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/packages/"),
        new PyPiMirrorInfo("tencent", "腾讯云 Tencent", "https://mirrors.cloud.tencent.com/pypi/simple/", "https://mirrors.cloud.tencent.com/pypi/packages/"),
        new PyPiMirrorInfo("aliyun", "阿里云 Aliyun", "https://mirrors.aliyun.com/pypi/simple/", "https://mirrors.aliyun.com/pypi/packages/"),
        new PyPiMirrorInfo("huawei", "华为云 Huawei", "https://repo.huaweicloud.com/repository/pypi/simple/", "https://repo.huaweicloud.com/repository/pypi/packages/"),
        new PyPiMirrorInfo("ustc", "中科大 USTC", "https://mirrors.ustc.edu.cn/pypi/simple/", "https://mirrors.ustc.edu.cn/pypi/packages/"),
        new PyPiMirrorInfo("bfsu", "北外 BFSU", "https://mirrors.bfsu.edu.cn/pypi/web/simple/", "https://mirrors.bfsu.edu.cn/pypi/web/packages/"),
        new PyPiMirrorInfo("pypi", "PyPI Official", "https://pypi.org/simple/", "https://files.pythonhosted.org/packages/")
    };

    private const int DefaultThreadsPerFile = 4;
    private const int MaxConcurrentPackages = 3;
    private const long MinMultiThreadBytes = 8 * 1024 * 1024; // 8 MB

    private static readonly (string Package, string? PinnedVersion)[] OfficialRuntimeWheels =
    {
        ("onnxruntime-gpu", "1.19.2"),
        ("nvidia-cuda-runtime-cu12", null),
        ("nvidia-cublas-cu12", null),
        ("nvidia-cudnn-cu12", null),
        ("nvidia-cufft-cu12", null),
        ("nvidia-curand-cu12", null),
    };

    private static readonly (string Package, string? PinnedVersion)[] OfficialCpuRuntimeWheels =
    {
        ("onnxruntime", "1.19.2"),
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
    /// Concurrently probes all model mirrors (ModelScope, HF-Mirror, Hugging Face) and returns measured latencies.
    /// </summary>
    public static async Task<IReadOnlyList<MirrorProbeResult>> ProbeModelMirrorsAsync(CancellationToken ct = default)
    {
        var targets = new (string Id, string Label, string Url)[]
        {
            ("ms", "ModelScope", ModelScopeManifestUrl),
            ("hfm", "HF-Mirror", HfMirrorManifestUrl),
            ("hf", "Hugging Face", HuggingFaceManifestUrl)
        };
        return await ProbeAllAsync(targets, ct).ConfigureAwait(false);
    }

    /// <summary>
    /// Concurrently probes all configured PyPI mirrors and returns measured latencies.
    /// </summary>
    public static async Task<IReadOnlyList<MirrorProbeResult>> ProbeRuntimeMirrorsAsync(CancellationToken ct = default)
    {
        var targets = PyPiMirrors
            .Select(m => (m.Id, m.Label, m.SimpleBaseUrl + "onnxruntime-gpu/"))
            .ToArray();
        return await ProbeAllAsync(targets, ct).ConfigureAwait(false);
    }

    private static async Task<IReadOnlyList<MirrorProbeResult>> ProbeAllAsync(
        (string Id, string Label, string Url)[] targets, CancellationToken ct)
    {
        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
        http.DefaultRequestHeaders.UserAgent.ParseAdd("MamboTTS-Live/1.0");

        var tasks = targets.Select(async t =>
        {
            var sw = Stopwatch.StartNew();
            try
            {
                using var req = new HttpRequestMessage(HttpMethod.Head, t.Url);
                using var resp = await http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
                sw.Stop();
                bool ok = (int)resp.StatusCode >= 200 && (int)resp.StatusCode < 400;
                if (!ok && resp.StatusCode == HttpStatusCode.MethodNotAllowed)
                {
                    sw.Restart();
                    using var getReq = new HttpRequestMessage(HttpMethod.Get, t.Url);
                    getReq.Headers.Range = new RangeHeaderValue(0, 0);
                    using var getResp = await http.SendAsync(getReq, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
                    sw.Stop();
                    ok = (int)getResp.StatusCode >= 200 && (int)getResp.StatusCode < 400;
                }
                return new MirrorProbeResult(t.Id, t.Label, t.Url, ok ? Math.Max(1, (int)sw.ElapsedMilliseconds) : int.MaxValue, ok);
            }
            catch
            {
                return new MirrorProbeResult(t.Id, t.Label, t.Url, int.MaxValue, false);
            }
        });

        return await Task.WhenAll(tasks).ConfigureAwait(false);
    }

    /// <summary>
    /// Downloads ALL needed packages (shared-v4 + voice-manbo + official ORT/CUDA wheels) IN PARALLEL,
    /// with 4-thread segmented acceleration per large file, .part/.seg resumable cache, and SHA-256 verification.
    /// </summary>
    public static Task DownloadAllNeededInParallelAsync(
        string manifestUrl,
        string voiceModelTargetDir,
        string runtimeTargetDir,
        bool needModel,
        bool needRuntime,
        RuntimeMirrorMode runtimeMirrorMode,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken ct = default,
        RuntimePackageFlavor runtimeFlavor = RuntimePackageFlavor.CudaGpu) =>
        DownloadAllNeededInParallelAsync(
            manifestUrl, voiceModelTargetDir, runtimeTargetDir, needModel, needRuntime,
            runtimeMirrorMode == RuntimeMirrorMode.GlobalPyPiFirst ? "pypi" : "tuna",
            progress, ct, runtimeFlavor);

    public static async Task DownloadAllNeededInParallelAsync(
        string manifestUrl,
        string voiceModelTargetDir,
        string runtimeTargetDir,
        bool needModel,
        bool needRuntime,
        string runtimeMirrorId,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken ct = default,
        RuntimePackageFlavor runtimeFlavor = RuntimePackageFlavor.CudaGpu)
    {
        double freeGb = GetAvailableDiskSpaceGb(voiceModelTargetDir);
        if (freeGb >= 0 && freeGb < 4.5 && (needModel || needRuntime))
        {
            throw new IOException($"目标磁盘可用空间不足（当前仅剩 {freeGb:F1} GB，建议至少预留 5 GB）。");
        }

        var jobs = new List<PackageDownloadJob>();

        if (needModel)
        {
            // For CUDA GPU flavor, automatically prefer FP16 mixed-precision manifest (50% smaller, 50% less VRAM, 4-6x faster in-game).
            // For CPU-only flavor, keep FP32 manifest (avoids scalar FP16 emulation slowdown on CPUs without AVX-512 FP16).
            string effectiveManifestUrl = manifestUrl;
            if (runtimeFlavor == RuntimePackageFlavor.CudaGpu &&
                effectiveManifestUrl.EndsWith("/resource_manifest.json", StringComparison.OrdinalIgnoreCase))
            {
                effectiveManifestUrl = effectiveManifestUrl[..^"/resource_manifest.json".Length] + "/resource_manifest_fp16.json";
            }
            string json = await FetchManifestJsonWithFallbackAsync(effectiveManifestUrl, progress, ct).ConfigureAwait(false);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;

            if (root.TryGetProperty("shared_base", out var sb))
            {
                string sharedDir = ResolveSharedDirForVoice(voiceModelTargetDir);
                if (!File.Exists(Path.Combine(sharedDir, "roberta.onnx")) ||
                    !File.Exists(Path.Combine(sharedDir, "sovits_encp.onnx")) ||
                    !File.Exists(Path.Combine(sharedDir, "hifigan.onnx")))
                {
                    var urls = ReorderMirrorsByPreference(ExtractMirrors(sb), manifestUrl);
                    string sha = sb.TryGetProperty("sha256", out var s) ? (s.GetString() ?? "") : "";
                    long sz = sb.TryGetProperty("size_bytes", out var sbSz) ? sbSz.GetInt64() : 0;
                    string zipName = runtimeFlavor == RuntimePackageFlavor.CudaGpu ? "mambotts-shared-v4-fp16.zip" : "mambotts-shared-v4.zip";
                    string label = runtimeFlavor == RuntimePackageFlavor.CudaGpu ? "共享基模 shared-v4 (FP16)" : "共享基模 shared-v4";
                    jobs.Add(new PackageDownloadJob(label, urls, sha, sharedDir, zipName, sz, ExtractDllsOnly: false));
                }
            }

            if (root.TryGetProperty("model_pack", out var mp))
            {
                var urls = ReorderMirrorsByPreference(ExtractMirrors(mp), manifestUrl);
                string sha = mp.TryGetProperty("sha256", out var s) ? (s.GetString() ?? "") : "";
                long sz = mp.TryGetProperty("size_bytes", out var mpSz) ? mpSz.GetInt64() : 0;
                string zipName = runtimeFlavor == RuntimePackageFlavor.CudaGpu ? "mambotts-voice-manbo-v4-fp16.zip" : "mambotts-voice-manbo-v4.zip";
                string label = runtimeFlavor == RuntimePackageFlavor.CudaGpu ? "曼波角色包 (FP16)" : "曼波角色包";
                jobs.Add(new PackageDownloadJob(label, urls, sha, voiceModelTargetDir, zipName, sz, ExtractDllsOnly: false));
            }

            if (needRuntime && root.TryGetProperty("runtime", out var rt))
            {
                var urls = ExtractMirrors(rt);
                if (urls.Count > 0 && !urls[0].Contains("example.com", StringComparison.OrdinalIgnoreCase))
                {
                    string sha = rt.TryGetProperty("sha256", out var s) ? (s.GetString() ?? "") : "";
                    long sz = rt.TryGetProperty("size_bytes", out var rtSz) ? rtSz.GetInt64() : 0;
                    jobs.Add(new PackageDownloadJob("CUDA 运行库", urls, sha, runtimeTargetDir, "mambotts-runtime.zip", sz, ExtractDllsOnly: false));
                    needRuntime = false;
                }
            }
        }

        if (needRuntime)
        {
            var wheels = runtimeFlavor == RuntimePackageFlavor.CpuOnly ? OfficialCpuRuntimeWheels : OfficialRuntimeWheels;
            var orderedPyPi = OrderPyPiMirrors(runtimeMirrorId);
            progress?.Report(new DownloadProgress(0, $"正在通过 {orderedPyPi[0].Label} 并发解析 PyPI 运行库清单（{wheels.Length} 个包）..."));
            using var metaHttp = new HttpClient { Timeout = TimeSpan.FromSeconds(20) };
            metaHttp.DefaultRequestHeaders.UserAgent.ParseAdd("MamboTTS-Live/1.1");

            var resolveTasks = wheels.Select(async w =>
            {
                var (filename, mirrors, sha256, size) = await ResolveWindowsWheelFromMirrorsAsync(
                    metaHttp, w.Package, w.PinnedVersion, orderedPyPi, ct).ConfigureAwait(false);
                return new PackageDownloadJob(w.Package, mirrors, sha256, runtimeTargetDir, filename, size, ExtractDllsOnly: true);
            });

            var rtJobs = await Task.WhenAll(resolveTasks).ConfigureAwait(false);
            jobs.AddRange(rtJobs);
        }

        if (jobs.Count == 0)
        {
            progress?.Report(new DownloadProgress(100, "所有资源已就绪，无需下载。"));
            return;
        }

        // Parallel execution with aggregated total progress + speed across all concurrent jobs
        var jobWritten = new ConcurrentDictionary<string, long>();
        var jobTotal = new ConcurrentDictionary<string, long>();
        var jobState = new ConcurrentDictionary<string, string>();
        foreach (var j in jobs)
        {
            jobWritten[j.Label] = 0;
            jobTotal[j.Label] = j.EstimatedBytes;
            jobState[j.Label] = "排队中";
        }

        int completedCount = 0;
        long lastReportedBytes = 0;
        var speedSw = Stopwatch.StartNew();
        object aggLock = new();

        void ReportAggregated(bool force = false)
        {
            if (progress == null) return;
            if (!force && !Monitor.TryEnter(aggLock)) return;
            if (force) Monitor.Enter(aggLock);
            try
            {
                if (!force && speedSw.ElapsedMilliseconds < 250) return;
                long sumWritten = jobWritten.Values.Sum();
                long sumTotal = jobTotal.Values.Sum();
                double dt = Math.Max(0.05, speedSw.Elapsed.TotalSeconds);
                double speedMb = Math.Max(0, (sumWritten - lastReportedBytes) / 1048576.0 / dt);
                lastReportedBytes = sumWritten;
                speedSw.Restart();

                double pct = sumTotal > 0 ? Math.Clamp(sumWritten * 100.0 / sumTotal, 0, 100) : (completedCount * 100.0 / jobs.Count);
                var activeLabels = jobState.Where(kv => kv.Value == "下载中" || kv.Value == "校验/解压中").Select(kv => kv.Key).Take(3);
                string activeSummary = string.Join("、", activeLabels);
                string spd = speedMb > 0.05 ? $" · {speedMb:F1} MB/s" : "";
                string totalStr = sumTotal > 0
                    ? $"{sumWritten / 1048576.0:F1} / {sumTotal / 1048576.0:F1} MB ({pct:F0}%)"
                    : $"{sumWritten / 1048576.0:F1} MB";

                progress.Report(new DownloadProgress(
                    pct,
                    $"并行下载 ({completedCount}/{jobs.Count} 完成) · {totalStr}{spd}" +
                    (string.IsNullOrEmpty(activeSummary) ? "" : $"\n进行中：{activeSummary}")));
            }
            finally { Monitor.Exit(aggLock); }
        }

        using var sem = new SemaphoreSlim(MaxConcurrentPackages);
        var runTasks = jobs.Select(async job =>
        {
            await sem.WaitAsync(ct).ConfigureAwait(false);
            try
            {
                jobState[job.Label] = "下载中";
                ReportAggregated(force: true);

                Directory.CreateDirectory(job.TargetDir);
                string partPath = Path.Combine(job.TargetDir, job.CacheFileName + ".part");

                await DownloadFileWithResumeAsync(
                    job.MirrorUrls,
                    partPath,
                    job.ExpectedSha256,
                    job.Label,
                    onBytesUpdated: (w, t) =>
                    {
                        jobWritten[job.Label] = w;
                        if (t > 0) jobTotal[job.Label] = t;
                        ReportAggregated(force: false);
                    },
                    ct: ct,
                    threads: DefaultThreadsPerFile).ConfigureAwait(false);

                jobState[job.Label] = "校验/解压中";
                ReportAggregated(force: true);

                if (job.ExtractDllsOnly)
                {
                    await Task.Run(() => ExtractDllsFromWheel(partPath, job.TargetDir), ct).ConfigureAwait(false);
                }
                else
                {
                    await Task.Run(() => ZipFile.ExtractToDirectory(partPath, job.TargetDir, overwriteFiles: true), ct).ConfigureAwait(false);
                }

                try { File.Delete(partPath); } catch { }
                jobState[job.Label] = "已完成";
                Interlocked.Increment(ref completedCount);
                ReportAggregated(force: true);
            }
            finally
            {
                sem.Release();
            }
        });

        await Task.WhenAll(runTasks).ConfigureAwait(false);
        progress?.Report(new DownloadProgress(100, $"全部 {jobs.Count} 个资源包已并行下载、SHA-256 校验并解压完成！"));
    }

    // Backward-compatible overload
    public static Task DownloadFromManifestAsync(
        string manifestUrl,
        string voiceModelTargetDir,
        string runtimeTargetDir,
        bool needModel,
        bool needRuntime,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken ct = default,
        RuntimeMirrorMode runtimeMirrorMode = RuntimeMirrorMode.ChinaTunaFirst) =>
        DownloadAllNeededInParallelAsync(manifestUrl, voiceModelTargetDir, runtimeTargetDir, needModel, needRuntime, runtimeMirrorMode, progress, ct);

    public static async Task DownloadFileWithResumeAsync(
        IReadOnlyList<string> mirrorUrls,
        string partPath,
        string? expectedSha256,
        string label,
        Action<long, long>? onBytesUpdated = null,
        CancellationToken ct = default,
        int threads = DefaultThreadsPerFile)
    {
        if (mirrorUrls.Count == 0) throw new ArgumentException("At least one download URL is required.", nameof(mirrorUrls));
        Directory.CreateDirectory(Path.GetDirectoryName(partPath)!);

        if (!string.IsNullOrWhiteSpace(expectedSha256) && File.Exists(partPath))
        {
            string existingSha = await ComputeSha256Async(partPath, ct).ConfigureAwait(false);
            if (existingSha.Equals(expectedSha256.Trim(), StringComparison.OrdinalIgnoreCase))
            {
                long sz = new FileInfo(partPath).Length;
                onBytesUpdated?.Invoke(sz, sz);
                return;
            }
        }

        Exception? lastErr = null;
        using var handler = new SocketsHttpHandler
        {
            MaxConnectionsPerServer = Math.Max(8, threads * 2),
            PooledConnectionLifetime = TimeSpan.FromMinutes(10)
        };
        using var http = new HttpClient(handler) { Timeout = TimeSpan.FromMinutes(30) };
        http.DefaultRequestHeaders.UserAgent.ParseAdd("MamboTTS-Live/1.0");

        for (int idx = 0; idx < mirrorUrls.Count; idx++)
        {
            ct.ThrowIfCancellationRequested();
            string url = mirrorUrls[idx];
            try
            {
                var (supportsRange, totalBytes) = await ProbeRangeSupportAsync(http, url, ct).ConfigureAwait(false);
                if (threads > 1 && supportsRange && totalBytes >= MinMultiThreadBytes)
                {
                    await DownloadSegmentedAsync(http, url, partPath, totalBytes, threads, onBytesUpdated, ct).ConfigureAwait(false);
                }
                else
                {
                    await DownloadSingleStreamAsync(http, url, partPath, expectedSha256, onBytesUpdated, ct).ConfigureAwait(false);
                }

                if (!string.IsNullOrWhiteSpace(expectedSha256))
                {
                    string actual = await ComputeSha256Async(partPath, ct).ConfigureAwait(false);
                    if (!actual.Equals(expectedSha256.Trim(), StringComparison.OrdinalIgnoreCase))
                    {
                        try { File.Delete(partPath); } catch { }
                        throw new InvalidDataException($"[{label}] SHA-256 校验失败");
                    }
                }
                return;
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception ex) { lastErr = ex; }
        }

        throw new IOException($"[{label}] 所有镜像下载均失败：{lastErr?.Message}", lastErr);
    }

    private static async Task<(bool SupportsRange, long TotalBytes)> ProbeRangeSupportAsync(HttpClient http, string url, CancellationToken ct)
    {
        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Get, url);
            req.Headers.Range = new RangeHeaderValue(0, 0);
            using var resp = await http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
            if (resp.StatusCode == HttpStatusCode.PartialContent && resp.Content.Headers.ContentRange?.Length is long total && total > 0)
                return (true, total);
            if (resp.IsSuccessStatusCode && resp.Content.Headers.ContentLength is long cl && cl > 0)
                return (resp.Headers.AcceptRanges.Any(r => r.Equals("bytes", StringComparison.OrdinalIgnoreCase)), cl);
        }
        catch (OperationCanceledException) { throw; }
        catch { }
        return (false, -1);
    }

    private static async Task DownloadSegmentedAsync(
        HttpClient http, string url, string partPath, long totalBytes, int threads, Action<long, long>? onBytesUpdated, CancellationToken ct)
    {
        long chunkSize = (totalBytes + threads - 1) / threads;
        var segPaths = new string[threads];
        var segDone = new long[threads];

        for (int i = 0; i < threads; i++)
        {
            segPaths[i] = $"{partPath}.seg{i}";
            if (File.Exists(segPaths[i]))
            {
                long existing = new FileInfo(segPaths[i]).Length;
                long segStart = i * chunkSize;
                long segEnd = Math.Min(totalBytes - 1, segStart + chunkSize - 1);
                long segExpected = Math.Max(0, segEnd - segStart + 1);
                if (existing > segExpected) { File.Delete(segPaths[i]); existing = 0; }
                segDone[i] = existing;
            }
        }

        long totalWritten = segDone.Sum();
        onBytesUpdated?.Invoke(totalWritten, totalBytes);

        var tasks = new Task[threads];
        for (int i = 0; i < threads; i++)
        {
            int segIndex = i;
            long segStart = segIndex * chunkSize;
            long segEnd = Math.Min(totalBytes - 1, segStart + chunkSize - 1);
            if (segStart > segEnd) { tasks[segIndex] = Task.CompletedTask; continue; }

            tasks[segIndex] = Task.Run(async () =>
            {
                string segPath = segPaths[segIndex];
                long segExpected = segEnd - segStart + 1;
                long offset = segDone[segIndex];
                if (offset >= segExpected) return;

                using var req = new HttpRequestMessage(HttpMethod.Get, url);
                req.Headers.Range = new RangeHeaderValue(segStart + offset, segEnd);
                using var resp = await http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
                if (resp.StatusCode != HttpStatusCode.PartialContent)
                    throw new HttpRequestException($"Segment {segIndex} expected 206, got {(int)resp.StatusCode}");

                await using var src = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
                await using var dst = new FileStream(segPath, offset > 0 ? FileMode.Append : FileMode.Create, FileAccess.Write, FileShare.None, 81920, useAsync: true);
                var buf = new byte[81920];
                int n;
                while ((n = await src.ReadAsync(buf, ct).ConfigureAwait(false)) > 0)
                {
                    await dst.WriteAsync(buf.AsMemory(0, n), ct).ConfigureAwait(false);
                    long cur = Interlocked.Add(ref totalWritten, n);
                    onBytesUpdated?.Invoke(cur, totalBytes);
                }
            }, ct);
        }

        await Task.WhenAll(tasks).ConfigureAwait(false);
        onBytesUpdated?.Invoke(totalBytes, totalBytes);

        await using (var finalStream = new FileStream(partPath, FileMode.Create, FileAccess.Write, FileShare.None, 131072, useAsync: true))
        {
            var buf = new byte[131072];
            for (int i = 0; i < threads; i++)
            {
                if (!File.Exists(segPaths[i])) continue;
                await using var segStream = new FileStream(segPaths[i], FileMode.Open, FileAccess.Read, FileShare.Read, 131072, useAsync: true);
                int n;
                while ((n = await segStream.ReadAsync(buf, ct).ConfigureAwait(false)) > 0)
                    await finalStream.WriteAsync(buf.AsMemory(0, n), ct).ConfigureAwait(false);
            }
        }
        for (int i = 0; i < threads; i++)
        {
            try { if (File.Exists(segPaths[i])) File.Delete(segPaths[i]); } catch { }
        }
    }

    private static async Task DownloadSingleStreamAsync(
        HttpClient http, string url, string partPath, string? expectedSha256, Action<long, long>? onBytesUpdated, CancellationToken ct)
    {
        for (int attempt = 0; attempt < 2; attempt++)
        {
            long existingLen = File.Exists(partPath) ? new FileInfo(partPath).Length : 0;
            using var req = new HttpRequestMessage(HttpMethod.Get, url);
            if (existingLen > 0) req.Headers.Range = new RangeHeaderValue(existingLen, null);

            using var resp = await http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
            if (resp.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable && existingLen > 0)
            {
                if (!string.IsNullOrWhiteSpace(expectedSha256))
                {
                    string sha = await ComputeSha256Async(partPath, ct).ConfigureAwait(false);
                    if (sha.Equals(expectedSha256.Trim(), StringComparison.OrdinalIgnoreCase)) return;
                }
                File.Delete(partPath);
                continue;
            }
            resp.EnsureSuccessStatusCode();

            bool append = resp.StatusCode == HttpStatusCode.PartialContent && existingLen > 0;
            long total = -1;
            if (append && resp.Content.Headers.ContentRange?.Length is long crLen) total = crLen;
            else if (resp.Content.Headers.ContentLength is long cl) total = append ? existingLen + cl : cl;

            long written = append ? existingLen : 0;
            await using var src = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
            await using var dst = new FileStream(partPath, append ? FileMode.Append : FileMode.Create, FileAccess.Write, FileShare.None, 81920, useAsync: true);
            var buf = new byte[81920];
            int n;
            while ((n = await src.ReadAsync(buf, ct).ConfigureAwait(false)) > 0)
            {
                await dst.WriteAsync(buf.AsMemory(0, n), ct).ConfigureAwait(false);
                written += n;
                onBytesUpdated?.Invoke(written, total);
            }
            return;
        }
    }

    private static readonly Regex Pep503LinkRegex = new(
        @"<a\s+[^>]*href\s*=\s*[""']([^""']+)[""'][^>]*>([^<]*)</a>",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);

    private static IReadOnlyList<PyPiMirrorInfo> OrderPyPiMirrors(string preferredId)
    {
        var list = new List<PyPiMirrorInfo>(PyPiMirrors.Count);
        var primary = PyPiMirrors.FirstOrDefault(m => m.Id.Equals(preferredId, StringComparison.OrdinalIgnoreCase))
            ?? PyPiMirrors[0];
        list.Add(primary);
        foreach (var m in PyPiMirrors)
        {
            if (!m.Id.Equals(primary.Id, StringComparison.OrdinalIgnoreCase)) list.Add(m);
        }
        return list;
    }

    private static async Task<(string Filename, List<string> MirrorUrls, string Sha256, long Size)> ResolveWindowsWheelFromMirrorsAsync(
        HttpClient http, string package, string? pinnedVersion, IReadOnlyList<PyPiMirrorInfo> orderedMirrors, CancellationToken ct)
    {
        Exception? lastErr = null;

        // 1. Try PEP 503 Simple API directly on the preferred mirror first (works even when pypi.org is unreachable)
        foreach (var mirror in orderedMirrors)
        {
            ct.ThrowIfCancellationRequested();
            try
            {
                string simpleUrl = mirror.SimpleBaseUrl.TrimEnd('/') + "/" + package + "/";
                string html = await http.GetStringAsync(simpleUrl, ct).ConfigureAwait(false);
                var baseUri = new Uri(simpleUrl);

                string pkgPrefix = package.Replace('-', '_') + "-";
                (string Filename, string Url, string Sha256, Version Ver)? best = null;

                foreach (Match m in Pep503LinkRegex.Matches(html))
                {
                    string rawHref = WebUtility.HtmlDecode(m.Groups[1].Value.Trim());
                    string linkText = WebUtility.HtmlDecode(m.Groups[2].Value.Trim());

                    string sha256 = "";
                    string hrefNoHash = rawHref;
                    int hashIdx = rawHref.IndexOf('#');
                    if (hashIdx >= 0)
                    {
                        string frag = rawHref[(hashIdx + 1)..];
                        hrefNoHash = rawHref[..hashIdx];
                        if (frag.StartsWith("sha256=", StringComparison.OrdinalIgnoreCase))
                            sha256 = frag["sha256=".Length..].Trim();
                    }

                    string filename = !string.IsNullOrEmpty(linkText) && linkText.EndsWith(".whl", StringComparison.OrdinalIgnoreCase)
                        ? linkText
                        : Path.GetFileName(hrefNoHash);

                    if (!filename.EndsWith("win_amd64.whl", StringComparison.OrdinalIgnoreCase)) continue;
                    if (!filename.StartsWith(pkgPrefix, StringComparison.OrdinalIgnoreCase)) continue;

                    string rest = filename[pkgPrefix.Length..];
                    int dashIdx = rest.IndexOf('-');
                    if (dashIdx <= 0) continue;
                    string verStr = rest[..dashIdx];

                    if (!string.IsNullOrEmpty(pinnedVersion))
                    {
                        if (!verStr.Equals(pinnedVersion, StringComparison.OrdinalIgnoreCase)) continue;
                    }

                    var ver = ParseSortableVersion(verStr);
                    if (best == null || ver > best.Value.Ver)
                    {
                        string absUrl = new Uri(baseUri, hrefNoHash).ToString();
                        best = (filename, absUrl, sha256, ver);
                    }
                }

                if (best != null)
                {
                    var urls = BuildWheelMirrorUrls(best.Value.Url, orderedMirrors);
                    return (best.Value.Filename, urls, best.Value.Sha256, 0);
                }
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception ex) { lastErr = ex; }
        }

        // 2. Fallback to PyPI JSON API
        try
        {
            var (fn, officialUrl, sha, sz) = await ResolveWindowsWheelFromPyPiAsync(http, package, pinnedVersion, ct).ConfigureAwait(false);
            var urls = BuildWheelMirrorUrls(officialUrl, orderedMirrors);
            return (fn, urls, sha, sz);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            throw new IOException($"无法从任何 PyPI 镜像解析 {package}：{lastErr?.Message ?? ex.Message}", ex);
        }
    }

    private static List<string> BuildWheelMirrorUrls(string primaryUrl, IReadOnlyList<PyPiMirrorInfo> orderedMirrors)
    {
        var urls = new List<string> { primaryUrl };
        const string marker = "/packages/";
        int idx = primaryUrl.IndexOf(marker, StringComparison.OrdinalIgnoreCase);
        if (idx >= 0)
        {
            string relPath = primaryUrl[(idx + marker.Length)..];
            foreach (var m in orderedMirrors)
            {
                string candidate = m.PackagesBaseUrl.TrimEnd('/') + "/" + relPath;
                if (!urls.Any(u => u.Equals(candidate, StringComparison.OrdinalIgnoreCase)))
                {
                    urls.Add(candidate);
                }
            }
        }
        return urls;
    }

    private static async Task<(string Filename, string Url, string Sha256, long Size)> ResolveWindowsWheelFromPyPiAsync(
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

    private static bool TryPickWinWheel(JsonElement array, out (string Filename, string Url, string Sha256, long Size) result)
    {
        result = default;
        if (array.ValueKind != JsonValueKind.Array) return false;
        foreach (var item in array.EnumerateArray())
        {
            string fn = item.TryGetProperty("filename", out var f) ? (f.GetString() ?? "") : "";
            if (!fn.EndsWith("win_amd64.whl", StringComparison.OrdinalIgnoreCase)) continue;
            string url = item.TryGetProperty("url", out var u) ? (u.GetString() ?? "") : "";
            string sha = item.TryGetProperty("digests", out var d) && d.TryGetProperty("sha256", out var s) ? (s.GetString() ?? "") : "";
            long sz = item.TryGetProperty("size", out var szEl) ? szEl.GetInt64() : 0;
            if (!string.IsNullOrEmpty(url))
            {
                result = (fn, url, sha, sz);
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
            catch (Exception ex) when (ex is not OperationCanceledException) { last = ex; }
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

    private static List<string> ReorderMirrorsByPreference(List<string> mirrors, string selectedManifestUrl)
    {
        if (!Uri.TryCreate(selectedManifestUrl, UriKind.Absolute, out var selUri)) return mirrors;
        var host = selUri.Host;
        var ordered = mirrors.OrderBy(u => Uri.TryCreate(u, UriKind.Absolute, out var mu) && mu.Host.Equals(host, StringComparison.OrdinalIgnoreCase) ? 0 : 1).ToList();
        return ordered;
    }

    public static string ResolveSharedDirForVoice(string voiceDir)
    {
        var full = Path.GetFullPath(voiceDir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
        var parent = Directory.GetParent(full);
        if (parent != null && parent.Name.Equals("voices", StringComparison.OrdinalIgnoreCase) && parent.Parent != null)
            return Path.Combine(parent.Parent.FullName, "shared-v4");
        return Path.Combine(parent?.FullName ?? full, "shared-v4");
    }

    private sealed record PackageDownloadJob(
        string Label,
        IReadOnlyList<string> MirrorUrls,
        string ExpectedSha256,
        string TargetDir,
        string CacheFileName,
        long EstimatedBytes,
        bool ExtractDllsOnly);
}
