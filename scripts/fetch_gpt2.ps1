# Downloads the GPT-2 small weights and tokenizer files into models/gpt2/.
# Pinned to a fixed Hugging Face commit so the reference never changes underneath us.
# Plain HTTPS downloads, no huggingface CLI needed.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue' # the progress bar makes Invoke-WebRequest very slow

$Revision = '607a30d783dfa663caf39e06633721c8d4cfcd7e'
$Dest = Join-Path $PSScriptRoot '..\models\gpt2'
$Files = @(
    'model.safetensors', 'config.json', 'generation_config.json',
    'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'
)

New-Item -ItemType Directory -Force -Path $Dest | Out-Null

foreach ($File in $Files) {
    $Url = "https://huggingface.co/openai-community/gpt2/resolve/$Revision/$File"
    Write-Host "Downloading $File"
    Invoke-WebRequest -Uri $Url -OutFile (Join-Path $Dest $File)
}
