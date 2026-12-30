using System.Text.Json;
using MamboTTS.Application;
using MamboTTS.Domain;

namespace MamboTTS.Infrastructure.Persistence;

public sealed class SettingsStore : ISettingsStore
{
    private readonly string _path;
    private static readonly JsonSerializerOptions JsonOpts = new() { WriteIndented = true };

    public SettingsStore(string? path = null)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            _path = AppPaths.SettingsPath;
        }
        else
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            _path = path;
        }
    }

    public AppSettings Load()
    {
        if (!File.Exists(_path)) return new AppSettings();
        try
        {
            var json = File.ReadAllText(_path);
            return JsonSerializer.Deserialize<AppSettings>(json, JsonOpts) ?? new AppSettings();
        }
        catch
        {
            try { File.Copy(_path, _path + ".corrupt.bak", overwrite: true); } catch { }
            return new AppSettings();
        }
    }

    public void Save(AppSettings settings)
    {
        var tmp = _path + ".tmp";
        var json = JsonSerializer.Serialize(settings, JsonOpts);
        File.WriteAllText(tmp, json);
        File.Move(tmp, _path, overwrite: true);
    }
}

