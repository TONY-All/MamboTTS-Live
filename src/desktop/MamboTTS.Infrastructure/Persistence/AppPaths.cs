using System.Text.Json;
using MamboTTS.Domain;

namespace MamboTTS.Infrastructure.Persistence;

public sealed record ResourceValidationResult(
    bool IsReady,
    bool ModelPackReady,
    bool RuntimeReady,
    string ResolvedModelDir,
    string ResolvedOrtDllPath,
    string ResolvedExtraDllDir,
    IReadOnlyList<string> MissingItems);

public static class AppPaths
{
    private static readonly string[] RequiredOnnx =
    {
        "manifest.json",
        "roberta.onnx",
        "gpt_prefill.onnx",
        "gpt_decode.onnx",
        "sovits_encp.onnx",
        "cfm_step.onnx",
        "hifigan.onnx"
    };

    public static string? PortableRootDir
    {
        get
        {
            var baseDir = AppContext.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            if (File.Exists(Path.Combine(baseDir, "portable.flag"))) return baseDir;
            var parent = Directory.GetParent(baseDir);
            if (parent != null && File.Exists(Path.Combine(parent.FullName, "portable.flag"))) return parent.FullName;
            return null;
        }
    }

    public static bool IsPortable => PortableRootDir != null;

    public static string DataRootDir
    {
        get
        {
            var dir = PortableRootDir != null
                ? Path.Combine(PortableRootDir, "data")
                : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "MamboTTS-Live");
            Directory.CreateDirectory(dir);
            return dir;
        }
    }

    public static string SettingsPath => Path.Combine(DataRootDir, "settings.json");
    public static string DatabasePath => Path.Combine(DataRootDir, "mambo_live.db");
    public static string LogsDir
    {
        get
        {
            var dir = Path.Combine(DataRootDir, "logs");
            Directory.CreateDirectory(dir);
            return dir;
        }
    }

    public static string DefaultResourceRootDir => PortableRootDir
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "MamboTTS-Live");

    public static string DefaultModelsDir => Path.Combine(DefaultResourceRootDir, "models", "voices", "manbo");

    public static string DefaultRuntimeDir => Path.Combine(DefaultResourceRootDir, "runtime");

    public static string ResolveResourceRootDir(AppSettings settings)
    {
        if (!string.IsNullOrWhiteSpace(settings.RuntimeDir))
        {
            var rt = Path.GetFullPath(settings.RuntimeDir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
            var parent = Directory.GetParent(rt);
            if (parent != null && Path.GetFileName(rt).Equals("runtime", StringComparison.OrdinalIgnoreCase))
                return parent.FullName;
        }
        if (!string.IsNullOrWhiteSpace(settings.ModelPackDir))
        {
            var m = Path.GetFullPath(settings.ModelPackDir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
            var p1 = Directory.GetParent(m);
            var p2 = p1 != null ? Directory.GetParent(p1.FullName) : null;
            var p3 = p2 != null ? Directory.GetParent(p2.FullName) : null;
            if (p1 != null && p1.Name.Equals("voices", StringComparison.OrdinalIgnoreCase) &&
                p2 != null && p2.Name.Equals("models", StringComparison.OrdinalIgnoreCase) && p3 != null)
                return p3.FullName;
        }
        return DefaultResourceRootDir;
    }

    public static ResourceValidationResult ValidateResources(AppSettings settings)
    {
        var missing = new List<string>();

        // Resolve model pack directory (prefer split models/voices/manbo, fall back to legacy models/manbo-v4)
        var modelCandidates = new[]
        {
            settings.ModelPackDir,
            DefaultModelsDir,
            Path.Combine(AppContext.BaseDirectory, "models", "voices", "manbo"),
            Path.Combine(AppContext.BaseDirectory, "models", "manbo-v4")
        };
        string resolvedModel = "";
        foreach (var cand in modelCandidates)
        {
            if (!string.IsNullOrWhiteSpace(cand) && File.Exists(Path.Combine(cand, "manifest.json")))
            {
                resolvedModel = cand;
                break;
            }
        }
        if (string.IsNullOrEmpty(resolvedModel))
        {
            resolvedModel = string.IsNullOrWhiteSpace(settings.ModelPackDir) ? DefaultModelsDir : settings.ModelPackDir;
        }

        bool modelOk = ValidateModelManifest(resolvedModel, missing);

        // Resolve ORT + CUDA runtime directory
        var rtCandidates = new[]
        {
            settings.RuntimeDir,
            DefaultRuntimeDir,
            Path.Combine(AppContext.BaseDirectory, "runtime")
        };
        string resolvedOrt = "";
        string resolvedExtra = "";
        foreach (var cand in rtCandidates)
        {
            if (string.IsNullOrWhiteSpace(cand)) continue;
            var dll = Path.Combine(cand, "onnxruntime.dll");
            if (File.Exists(dll))
            {
                resolvedOrt = dll;
                resolvedExtra = cand;
                // If user pointed to an existing Python site-packages onnxruntime\capi dir, also resolve sibling torch\lib
                var siblingTorchLib = Path.GetFullPath(Path.Combine(cand, "..", "..", "torch", "lib"));
                if (cand.Contains("onnxruntime", StringComparison.OrdinalIgnoreCase) && Directory.Exists(siblingTorchLib))
                {
                    resolvedExtra = siblingTorchLib;
                }
                break;
            }
        }

        bool rtOk = !string.IsNullOrEmpty(resolvedOrt) && File.Exists(resolvedOrt);
        if (!rtOk)
        {
            missing.Add("运行库缺失：onnxruntime.dll（及 CUDA/cuDNN DLL）");
        }

        return new ResourceValidationResult(modelOk && rtOk, modelOk, rtOk, resolvedModel, resolvedOrt, resolvedExtra, missing);
    }

    private static bool ValidateModelManifest(string resolvedModel, List<string> missing)
    {
        var manifestPath = Path.Combine(resolvedModel, "manifest.json");
        if (!File.Exists(manifestPath))
        {
            missing.Add("模型文件缺失：manifest.json");
            return false;
        }

        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
            var root = doc.RootElement;
            if (root.TryGetProperty("models", out var modelsObj) && modelsObj.ValueKind == JsonValueKind.Object)
            {
                bool ok = true;
                foreach (var req in RequiredOnnx)
                {
                    if (req == "manifest.json") continue;
                    string rel = req;
                    if (modelsObj.TryGetProperty(req, out var meta) &&
                        meta.TryGetProperty("file", out var fp) &&
                        !string.IsNullOrWhiteSpace(fp.GetString()))
                    {
                        rel = fp.GetString()!;
                    }
                    string full = Path.GetFullPath(Path.Combine(resolvedModel, rel));
                    if (!File.Exists(full))
                    {
                        ok = false;
                        missing.Add($"模型文件缺失：{req}");
                    }
                }
                if (root.TryGetProperty("external_weights", out var extObj) && extObj.ValueKind == JsonValueKind.Object)
                {
                    foreach (var prop in extObj.EnumerateObject())
                    {
                        string rel = prop.Value.TryGetProperty("file", out var fp) && !string.IsNullOrWhiteSpace(fp.GetString())
                            ? fp.GetString()!
                            : prop.Name;
                        string full = Path.GetFullPath(Path.Combine(resolvedModel, rel));
                        if (!File.Exists(full))
                        {
                            ok = false;
                            missing.Add($"外部权重缺失：{prop.Name}");
                        }
                    }
                }
                return ok;
            }
        }
        catch
        {
            // Fall back to flat directory check below
        }

        bool flatOk = true;
        foreach (var f in RequiredOnnx)
        {
            if (!File.Exists(Path.Combine(resolvedModel, f)))
            {
                flatOk = false;
                missing.Add($"模型文件缺失：{f}");
            }
        }
        return flatOk;
    }
}
