using System.Globalization;

namespace MamboTTS.Domain;

public static class GraphemeHelper
{
    public static int CountGraphemes(string? text)
    {
        if (string.IsNullOrEmpty(text)) return 0;
        int count = 0;
        var enumerator = StringInfo.GetTextElementEnumerator(text);
        while (enumerator.MoveNext())
        {
            count++;
        }
        return count;
    }
}
