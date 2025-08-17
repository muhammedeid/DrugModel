using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace CharProt.Shared;

// TorchSharp 0.105.1: inherit generic Module<Tensor,Tensor> so we can override forward(Tensor)
public sealed class MultiKernelCharCNN : torch.nn.Module<Tensor, Tensor>
{
    private readonly Module<Tensor, Tensor> emb;
    private readonly Module<Tensor, Tensor> conv2, conv3;
    private readonly Module<Tensor, Tensor> pool2, pool3;
    private readonly Module<Tensor, Tensor> fc;

    public int MaxLen { get; }
    public int VocabSize { get; }
    public int OutChannels { get; }
    public int EmbedDim { get; }

    public MultiKernelCharCNN(int vocabSize, int numClasses, int embedDim = 50, int outChannels = 128, int maxLen = 30)
        : base(nameof(MultiKernelCharCNN))
    {
        VocabSize = vocabSize;
        OutChannels = outChannels;
        EmbedDim = embedDim;
        MaxLen = maxLen;

        emb = Embedding(vocabSize, embedDim);
        // Use positional parameters in 0.105.1 (no named 'kernelSize'): in_channels, out_channels, kernel_size, stride, padding
        conv2 = Conv1d(embedDim, outChannels, 2, 1, 1);
        conv3 = Conv1d(embedDim, outChannels, 3, 1, 1);
        pool2 = AdaptiveMaxPool1d(1);
        pool3 = AdaptiveMaxPool1d(1);
        // Linear expects (in_features, out_features)
        fc = Linear(outChannels * 2, numClasses);

        RegisterComponents();
    }

    public Tensor Features(Tensor x)  // x: [B,L] int64
    {
        // Embedding -> [B,L,E] -> transpose to [B,E,L] for Conv1d
        var e = emb.forward(x).transpose(1, 2);
        var x2 = torch.nn.functional.relu(conv2.forward(e));
        var x3 = torch.nn.functional.relu(conv3.forward(e));
        x2 = pool2.forward(x2).squeeze(2);  // [B,C]
        x3 = pool3.forward(x3).squeeze(2);  // [B,C]
        return torch.cat(new[] { x2, x3 }, 1); // [B, 2C]
    }

    public override Tensor forward(Tensor x)  // logits [B, num_classes]
        => fc.forward(Features(x));
}