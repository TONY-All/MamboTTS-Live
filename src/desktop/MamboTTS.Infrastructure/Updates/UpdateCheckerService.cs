using System.Net.Http.Headers;
using System.Text.Json;

namespace MamboTTS.Infrastructure.Updates;

public sealed record UpdateCheckResult(
    bool Ok,
    bool HasUpdate,
    string CurrentVersion,
    string LatestVersion,
    string ReleaseUrl,
    string ReleaseNotes,
    string Error);

public static class UpdateCheckerService
{
    public const string CurrentVersion = "1.0.0";

    public static bool IsNewerVersion(string currentVer, string latestTag)
    {
        var cClean = currentVer.Trim().TrimStart('v', 'V');
        var lClean = latestTag.Trim().TrimStart('v', 'V');
        int dashIdx = lClean.IndexOf('-');
        if (dashIdx > 0) lClean = lClean[..dashIdx];
        if (Version.TryParse(cClean, out var cv) && Version.TryParse(lClean, out var lv))
        {
            return lv > cv;
        }
        return false;
    }

    public static async Task<UpdateCheckResult> CheckGitHubReleaseAsync(string repoSlug, CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(repoSlug) || !repoSlug.Contains('/'))
        {
            return new UpdateCheckResult(false, false, CurrentVersion, "", "", "", "未配置 GitHub 仓库（如 owner/MamboTTS-Live）");
        }

        try
        {
            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(10) };
            http.DefaultRequestHeaders.UserAgent.Add(new ProductInfoHeaderValue("MamboTTS-Live", CurrentVersion));
            http.DefaultRequestHeaders.Accept.Add(new MediaTypeWithQualityHeaderValue("application/vnd.github+json"));

            var url = $"https://api.github.com/repos/{repoSlug.Trim().Trim('/')}/releases/latest";
            using var resp = await http.GetAsync(url, ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode)
            {
                return new UpdateCheckResult(false, false, CurrentVersion, "", "", "", $"请求失败（HTTP {(int)resp.StatusCode}）");
            }
            var json = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            string tag = root.TryGetProperty("tag_name", out var t) ? (t.GetString() ?? "") : "";
            string htmlUrl = root.TryGetProperty("html_url", out var u) ? (u.GetString() ?? "") : "";
            string body = root.TryGetProperty("body", out var b) ? (b.GetString() ?? "") : "";
            bool hasNew = IsNewerVersion(CurrentVersion, tag);
            return new UpdateCheckResult(true, hasNew, CurrentVersion, tag, htmlUrl, body, "");
        }
        catch (Exception ex)
        {
            return new UpdateCheckResult(false, false, CurrentVersion, "", "", "", $"检查更新失败：{ex.Message}");
        }
    }
}
