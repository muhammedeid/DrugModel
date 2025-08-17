using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.optim;
using CharProt.Shared;

var dataPath = args.FirstOrDefault(a => a.StartsWith("--med="))?.Split('=')[1] ?? "med.txt";
var outPath = args.FirstOrDefault(a => a.StartsWith("--out="))?.Split('=')[1] ?? "models/charcnn_multikernel.ts";
int maxLen = int.TryParse(args.FirstOrDefault(a => a.StartsWith("--maxlen="))?.Split('=')[1], out var ml) ? ml : 30;
int epochs = int.TryParse(args.FirstOrDefault(a => a.StartsWith("--epochs="))?.Split('=')[1], out var ep) ? ep : 8;
int batch = int.TryParse(args.FirstOrDefault(a => a.StartsWith("--batch="))?.Split('=')[1], out var bs) ? bs : 128;
int perWord = int.TryParse(args.FirstOrDefault(a => a.StartsWith("--aug="))?.Split('=')[1], out var aw) ? aw : 24;
float lr = float.TryParse(args.FirstOrDefault(a => a.StartsWith("--lr="))?.Split('=')[1], out var lrv) ? lrv : 3e-3f;

if (!File.Exists(dataPath)) { Console.WriteLine($"med.txt not found at {dataPath}"); return; }
var labels = File.ReadAllLines(dataPath).Where(l => !string.IsNullOrWhiteSpace(l)).Select(l => l.Trim().ToLower()).ToArray();
if (labels.Length == 0) { Console.WriteLine("med.txt is empty"); return; }

var indexer = new CharIndexer(maxLen);
var device = torch.cuda.is_available() ? torch.CUDA : torch.CPU;

using var model = new CharProt.Shared.MultiKernelCharCNN(indexer.VocabSize, labels.Length, embedDim: 50, outChannels: 128, maxLen: maxLen).to(device);
var loss = torch.nn.CrossEntropyLoss();
var opt = Adam(model.parameters(), lr: lr);

Console.WriteLine($"Training on {device.type} | Classes={labels.Length} | MaxLen={maxLen}");
var dataset = BuildDataset(labels, indexer, perWord);
var total = dataset.Count;
Console.WriteLine($"Samples: {total}  (≈ {(perWord + 1)} per label)");

for (int epoch = 1; epoch <= epochs; epoch++)
{
    Shuffle(dataset);

    double sumLoss = 0; int seen = 0;
    foreach (var batchChunk in dataset.Chunk(batch))
    {
        var x = torch.stack(batchChunk.Select(s => s.Input).ToArray()).to(device);
        var y = torch.tensor(batchChunk.Select(s => s.Label).ToArray(), dtype: ScalarType.Int64, device: device);

        model.train();
        opt.zero_grad();
        var logits = model.forward(x);
        var l = loss.forward(logits, y);
        l.backward();
        opt.step();

        sumLoss += l.ToSingle() * (int)y.shape[0];
        seen += (int)y.shape[0]; // explicit cast from long -> int
    }

    Console.WriteLine($"Epoch {epoch}/{epochs} | loss={(sumLoss / seen):F4}");
}

Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outPath)) ?? ".");
model.save(outPath);
File.WriteAllLines("labels.txt", labels);
Console.WriteLine($"Saved weights: {outPath} and labels.txt");

static List<(Tensor Input, long Label)> BuildDataset(string[] labels, CharIndexer indexer, int augPerWord)
{
    var list = new List<(Tensor, long)>(labels.Length * (augPerWord + 1));
    for (int i = 0; i < labels.Length; i++)
    {
        foreach (var s in Typos.Augment(labels[i], augPerWord))
        {
            var indices = indexer.ToIndices(s);
            var t = torch.tensor(indices, dtype: ScalarType.Int64);
            list.Add((t, (long)i));
        }
    }
    return list;
}

static void Shuffle<T>(IList<T> a)
{
    var r = new Random();
    for (int i = a.Count - 1; i > 0; i--) { var j = r.Next(i + 1); (a[i], a[j]) = (a[j], a[i]); }
}