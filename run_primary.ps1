$ErrorActionPreference = "Stop"
python code/oulad_complete_analysis.py --data-dir data --output-dir outputs
python code/oulad_overleaf_export.py --output-dir outputs --paper-dir paper
Write-Host "Primary analysis and Overleaf export completed."
