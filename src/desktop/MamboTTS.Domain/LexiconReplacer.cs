using System.Text;

namespace MamboTTS.Domain;

/// <summary>
/// Implements PRD §5 pronunciation dictionary rules:
/// - Literal match (no regex)
/// - ASCII English case-insensitive
/// - Protects ASCII alphanumeric boundaries (e.g. UE5 matches "用 ue5 做", NOT "UE50" or "XUE5")
/// - Longest valid match at each position
/// - Single-pass non-recursive (replacement output is never re-matched)
/// </summary>
public static class LexiconReplacer
{
    private static bool IsAsciiAlnum(char c) =>
        (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');

    public static string Apply(string input, IReadOnlyList<LexiconEntry>? entries)
    {
        if (string.IsNullOrEmpty(input) || entries == null || entries.Count == 0)
            return input;

        // Sort by source term length descending for longest-match-first
        var valid = entries
            .Where(e => !string.IsNullOrEmpty(e.SourceTerm))
            .OrderByDescending(e => e.SourceTerm.Length)
            .ToList();
        if (valid.Count == 0) return input;

        var sb = new StringBuilder(input.Length + 16);
        int i = 0;
        while (i < input.Length)
        {
            LexiconEntry? matched = null;
            foreach (var entry in valid)
            {
                string term = entry.SourceTerm;
                if (i + term.Length > input.Length) continue;
                if (!input.AsSpan(i, term.Length).Equals(term.AsSpan(), StringComparison.OrdinalIgnoreCase))
                    continue;

                // Boundary protection for ASCII letters/digits
                bool startAlnum = IsAsciiAlnum(term[0]);
                bool endAlnum = IsAsciiAlnum(term[^1]);
                if (startAlnum && i > 0 && IsAsciiAlnum(input[i - 1]))
                    continue;
                if (endAlnum && i + term.Length < input.Length && IsAsciiAlnum(input[i + term.Length]))
                    continue;

                matched = entry;
                break; // sorted by length desc -> first valid is longest valid match
            }

            if (matched != null)
            {
                sb.Append(matched.ReadingText);
                i += matched.SourceTerm.Length;
            }
            else
            {
                sb.Append(input[i]);
                i++;
            }
        }
        return sb.ToString();
    }
}
