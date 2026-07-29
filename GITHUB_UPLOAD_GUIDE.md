# Upload this project to GitHub from VS Code

## Before uploading

1. Extract this repository ZIP into a permanent folder such as:
   `C:\Users\gouta\Documents\oulad-early-risk-prediction`
2. Do not copy the raw OULAD CSV files into GitHub. The `.gitignore` file blocks them, but still verify before committing.
3. Open the extracted main folder in VS Code using **File → Open Folder**.

## Create the empty GitHub repository

1. Sign in to GitHub in your browser.
2. Choose **New repository**.
3. Repository name: `oulad-early-risk-prediction`
4. Description: `Leakage-controlled landmark prediction of academic risk using OULAD.`
5. Choose **Public** so it can be shared in applications.
6. Do not initialize the repository with another README, `.gitignore`, or license because those files already exist here.
7. Create the repository.

## Connect and upload from the VS Code terminal

Open **Terminal → New Terminal** and run:

```powershell
git --version
```

If Git is installed, continue:

```powershell
git init
git add .
git status
git commit -m "Initial reproducible OULAD early-risk study"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/oulad-early-risk-prediction.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your real GitHub username.

The browser may open to authorize GitHub. Complete that authorization and return to VS Code.

## Verify the upload

Open the repository page and confirm that it shows:

- `README.md`
- `code/`
- `paper/`
- `docs/`
- `MODEL_CARD.md`
- `CITATION.cff`
- `LICENSE`

Confirm that the `data/` folder contains only `README.md`, not the seven raw CSV files.

## Update the placeholder repository URL

Open `CITATION.cff` and replace:

```text
https://github.com/USERNAME/oulad-early-risk-prediction
```

with your real repository address. Then run:

```powershell
git add CITATION.cff
git commit -m "Add repository citation URL"
git push
```

## Upload later changes

After changing code, paper, or results:

```powershell
git status
git add .
git commit -m "Describe the change clearly"
git push
```

Examples of useful commit messages:

```text
Add repeated presentation-split robustness analysis
Add capacity-aware alert policy results
Revise related work and limitations
Update paper tables after robustness run
```

## Create a versioned research release

After the paper reaches a stable version:

1. Open the GitHub repository.
2. Choose **Releases → Create a new release**.
3. Tag: `v1.0.0`
4. Title: `OULAD early-risk paper reproducibility release`
5. Describe the paper version, data source, primary result, and reproduction commands.
6. Attach the compiled manuscript PDF only after checking it carefully.

A later step can archive the GitHub release in Zenodo to obtain a DOI.
