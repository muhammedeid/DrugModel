# CharProt.Net (.NET 8, TorchSharp 0.105.1, CPU) — FIXED

This build fixes TorchSharp API usage:
- Derives from `torch.nn.Module`
- Layers typed as `Module`
- Uses `model.load(path)` instance method
- `relu` via `torch.nn.functional.relu(...)`

## Build
```bash
dotnet restore
dotnet build
```

## Train
```bash
dotnet run --project src/CharProt.Train/CharProt.Train.csproj --   --med=./med.txt --out=./models/charcnn_multikernel.ts --maxlen=30 --epochs=8 --batch=128 --aug=24 --lr=0.003
```

## Run API
```bash
export APIKEY="changeme-strong-key"   # Windows: setx APIKEY "changeme-strong-key"
dotnet run --project src/CharProt.Api/CharProt.Api.csproj
# Swagger: http://localhost:8080/swagger
```