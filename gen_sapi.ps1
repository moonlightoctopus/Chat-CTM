# Synthesize speech with the built-in Windows voices. Input TSV columns: id <tab> voice <tab> rate <tab> text
param([string]$Tsv, [string]$OutDir)
Add-Type -AssemblyName System.Speech
New-Item -ItemType Directory -Force $OutDir | Out-Null
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
foreach ($line in Get-Content $Tsv) {
    $f = $line -split "`t"
    $path = Join-Path $OutDir ($f[0] + ".wav")
    if (Test-Path $path) { continue }
    $s.SelectVoice($f[1])
    $s.Rate = [int]$f[2]
    $s.SetOutputToWaveFile($path, $fmt)
    $s.Speak($f[3])
    $s.SetOutputToNull()
}
