using System.Reflection;
using Microsoft.OpenApi.Models;
using TorchSharp;
using static TorchSharp.torch;
using CharProt.Shared;

var builder = WebApplication.CreateBuilder(args);

// --- Config ---
var cfg = builder.Configuration;
string weights = cfg["ModelPath"] ?? "../../models/charcnn_multikernel.ts";
string labelsPath = cfg["LabelsPath"] ?? "../../labels.txt";
int maxLen = int.TryParse(cfg["MaxLen"], out var ml) ? ml : 30;
string? apiKey = cfg["ApiKey"] ?? Environment.GetEnvironmentVariable("APIKEY") ?? "changeme-strong-key";

// --- Services ---
builder.Services.AddCors(o => o.AddDefaultPolicy(p => p.AllowAnyOrigin().AllowAnyHeader().AllowAnyMethod()));
builder.Services.AddEndpointsApiExplorer();
builder.Services.AddSwaggerGen(c =>
{
    c.SwaggerDoc("v1", new OpenApiInfo { Title = "CharProt API", Version = "v1" });
    c.AddSecurityDefinition("ApiKey", new OpenApiSecurityScheme
    {
        Description = "Use header: X-API-KEY",
        Type = SecuritySchemeType.ApiKey,
        Name = "X-API-KEY",
        In = ParameterLocation.Header,
        Scheme = "ApiKeyScheme"
    });
    c.AddSecurityRequirement(new OpenApiSecurityRequirement
    {
        {
            new OpenApiSecurityScheme
            {
                Reference = new OpenApiReference { Type = ReferenceType.SecurityScheme, Id = "ApiKey" }
            },
            Array.Empty<string>()
        }
    });

    var xmlName = $"{Assembly.GetExecutingAssembly().GetName().Name}.xml";
    var xmlPath = Path.Combine(AppContext.BaseDirectory, xmlName);
    if (File.Exists(xmlPath)) c.IncludeXmlComments(xmlPath, includeControllerXmlComments: true);
});

var app = builder.Build();
app.UseCors();
app.UseSwagger();
app.UseSwaggerUI();

// API Key middleware
app.Use(async (ctx, next) =>
{
    var path = ctx.Request.Path.Value ?? "";
    if (path.StartsWith("/swagger") || path.Equals("/healthz", StringComparison.OrdinalIgnoreCase))
    {
        await next(); return;
    }
    if (!ctx.Request.Headers.TryGetValue("X-API-KEY", out var provided) || string.IsNullOrWhiteSpace(apiKey) || provided != apiKey)
    {
        ctx.Response.StatusCode = 401;
        await ctx.Response.WriteAsJsonAsync(new { error = "Unauthorized" });
        return;
    }
    await next();
});

if (!File.Exists(weights)) throw new FileNotFoundException("Weights not found", weights);
if (!File.Exists(labelsPath)) throw new FileNotFoundException("labels.txt not found", labelsPath);
var labels = File.ReadAllLines(labelsPath).Where(s => !string.IsNullOrWhiteSpace(s)).Select(s => s.Trim()).ToArray();
var indexer = new CharIndexer(maxLen);
var device = torch.cuda.is_available() ? torch.CUDA : torch.CPU;

var model = new MultiKernelCharCNN(indexer.VocabSize, labels.Length, 50, 128, maxLen).to(device);
// Load serialized parameters into this instance
model.load(weights);

app.MapGet("/healthz", () => Results.Ok(new { ok = true, device = device.type.ToString(), classes = labels.Length }));

app.MapPost("/predict", (RequestDto req) =>
{
    if (string.IsNullOrWhiteSpace(req.Text)) return Results.BadRequest(new { error = "Text is required" });
    var ids = indexer.ToIndices(req.Text);
    using var x = torch.tensor(ids, dtype: ScalarType.Int64).unsqueeze(0).to(device);
    using var logits = model.forward(x).cpu();
    var probs = ApiHelpers.Softmax1D(logits).ToArray();
    var topK = Math.Clamp(req.TopK ?? 3, 1, labels.Length);
    var result = probs.Select((p, i) => (i, p))
        .OrderByDescending(t => t.p)
        .Take(topK)
        .Select(t => new Match(labels[t.i], t.p))
        .ToArray();
    return Results.Ok(new ResponseDto(req.Text, result));
});

app.MapPost("/correct", (RequestDto req) =>
{
    if (string.IsNullOrWhiteSpace(req.Text)) return Results.BadRequest(new { error = "Text is required" });
    var ids = indexer.ToIndices(req.Text);
    using var x = torch.tensor(ids, dtype: ScalarType.Int64).unsqueeze(0).to(device);
    using var feat = model.Features(x).cpu(); // [1,2C]
    var q = ApiHelpers.L2Normalize(feat.data<float>().ToArray());

    var sims = labels.Select((lbl, i) =>
    {
        using var xi = torch.tensor(indexer.ToIndices(lbl), dtype: ScalarType.Int64).unsqueeze(0).to(device);
        using var fi = model.Features(xi).cpu();
        var vi = ApiHelpers.L2Normalize(fi.data<float>().ToArray());
        return (i, ApiHelpers.Cosine(q, vi));
    });

    var topK = Math.Clamp(req.TopK ?? 3, 1, labels.Length);
    var result = sims.OrderByDescending(s => s.Item2).Take(topK)
        .Select(s => new Match(labels[s.i], s.Item2))
        .ToArray();
    return Results.Ok(new ResponseDto(req.Text, result));
});

app.Run();

// ===== Types & helpers (after top-level statements) =====
record RequestDto(string Text, int? TopK);
record ResponseDto(string Input, Match[] Matches);
record Match(string Drug, float Score);

static class ApiHelpers
{
    public static IEnumerable<float> Softmax1D(Tensor logits)
    {
        var arr = logits.squeeze().data<float>().ToArray();
        var max = arr.Max();
        var exps = arr.Select(v => MathF.Exp(v - max)).ToArray();
        var sum = exps.Sum();
        for (int i = 0; i < exps.Length; i++) exps[i] /= sum;
        return exps;
    }

    public static float[] L2Normalize(float[] v)
    {
        double n = 0; for (int i = 0; i < v.Length; i++) n += v[i] * v[i];
        n = Math.Sqrt(n);
        if (n == 0) return v.Select(_ => 0f).ToArray();
        var o = new float[v.Length];
        for (int i = 0; i < v.Length; i++) o[i] = (float)(v[i] / n);
        return o;
    }

    public static float Cosine(float[] a, float[] b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
        var denom = Math.Sqrt(na) * Math.Sqrt(nb);
        return denom == 0 ? 0f : (float)(dot / denom);
    }
}