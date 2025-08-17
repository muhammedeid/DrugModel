namespace CharProt.Shared;

public sealed class CharIndexer
{
    // must match training: " " + a-z
    private const string Vocab = " abcdefghijklmnopqrstuvwxyz";
    private readonly Dictionary<char,int> _map = Vocab
        .Select((c,i) => (c,i)).ToDictionary(t => t.c, t => t.i);

    public int MaxLen { get; }
    public int VocabSize => Vocab.Length;
    public CharIndexer(int maxLen) => MaxLen = maxLen;

    public long[] ToIndices(string? text)
    {
        var t = (text ?? string.Empty).ToLowerInvariant();
        if (t.Length > MaxLen) t = t[..MaxLen];
        if (t.Length < MaxLen) t = t.PadRight(MaxLen, ' ');
        var arr = new long[MaxLen];
        for (int i = 0; i < MaxLen; i++)
            arr[i] = _map.TryGetValue(t[i], out var idx) ? idx : 0;
        return arr;
    }
}