namespace CharProt.Shared;

public static class Typos
{
    private static readonly Random Rng = new();
    private static readonly char[] Alphabet = "abcdefghijklmnopqrstuvwxyz".ToCharArray();

    public static IEnumerable<string> Augment(string word, int countPerWord = 20)
    {
        yield return word; // include clean form
        for (int i = 0; i < countPerWord; i++)
        {
            switch (Rng.Next(4))
            {
                case 0: yield return Delete(word); break;
                case 1: yield return Substitute(word); break;
                case 2: yield return Insert(word); break;
                default: yield return Transpose(word); break;
            }
        }
    }

    static string Delete(string w)     => w.Length < 2 ? w : w.Remove(Rng.Next(w.Length), 1);
    static string Substitute(string w) => w.Length == 0 ? w : ReplaceAt(w, Rng.Next(w.Length), Alphabet[Rng.Next(Alphabet.Length)]);
    static string Insert(string w)
    {
        var pos = Rng.Next(w.Length + 1);
        return w.Insert(pos, Alphabet[Rng.Next(Alphabet.Length)].ToString());
    }
    static string Transpose(string w)
    {
        if (w.Length < 2) return w;
        var i = Rng.Next(w.Length - 1);
        var a = w.ToCharArray();
        (a[i], a[i+1]) = (a[i+1], a[i]);
        return new string(a);
    }
    static string ReplaceAt(string s, int index, char c)
    {
        var a = s.ToCharArray(); a[index] = c; return new string(a);
    }
}