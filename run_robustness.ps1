$ErrorActionPreference = "Stop"
python code/oulad_robustness_analysis.py --data-dir data --output-dir outputs --repeats 20 --bootstrap-reps 1000
python code/oulad_robustness_export.py --output-dir outputs --paper-dir paper
Write-Host "Advanced robustness analysis and LaTeX export completed."
