<#
Simple PowerShell helper to initialize a git repo, create a first commit, and push to a GitHub remote.
Usage: .\push_to_github.ps1 -RemoteUrl "git@github.com:USER/REPO.git" -Branch "main" -UseSsh $true
#>
param(
    [Parameter(Mandatory=$true)]
    [string]$RemoteUrl,

    [string]$Branch = "main",

    [bool]$UseSsh = $false
)

# Ensure git is installed
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Error "git not found. Install Git for Windows: https://git-scm.com/download/win"
    exit 1
}

Write-Host "Initializing repository in $(Get-Location)"
if (-not (Test-Path .git)) {
    git init
}

Write-Host "Adding files and creating initial commit"
git add .
git commit -m "Initial commit: add Multimodel RAG code" 2>$null

Write-Host "Adding remote $RemoteUrl"
# Set or update origin
if ((git remote) -contains "origin") {
    git remote remove origin
}

git remote add origin $RemoteUrl

Write-Host "Pushing to $RemoteUrl on branch $Branch"
# If branch doesn't exist locally, create it
if (-not (git show-ref --verify --quiet refs/heads/$Branch)) {
    git checkout -b $Branch
}

git push -u origin $Branch

Write-Host "Done. If push required authentication, follow the prompts or set up a PAT/SSH key."
