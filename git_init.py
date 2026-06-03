import subprocess
import os
import sys

git_path = r"C:\Program Files\Git\cmd\git.exe"

if not os.path.exists(git_path):
    print(f"Error: Git not found at {git_path}")
    sys.exit(1)

def run_git(args):
    cmd = [git_path] + args
    print(f"--> Running: git {' '.join(args)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout.strip())
    if result.stderr:
        print(result.stderr.strip())
    return result.returncode

# Initialize repository
run_git(["init"])

# Set local git identity for this repo
run_git(["config", "user.email", "mahmoud1641998@users.noreply.github.com"])
run_git(["config", "user.name", "mahmoud1641998"])

# Remove existing remote if present (to avoid errors)
run_git(["remote", "remove", "origin"])

# Add new remote origin
run_git(["remote", "add", "origin", "https://github.com/mahmoud1641998/Helmet_detection-.git"])

# Rename branch to main
run_git(["branch", "-M", "main"])

# Stage all files
run_git(["add", "."])

# Create commit
run_git(["commit", "-m", "Initial commit: Production-ready YOLOv8 Helmet Detection Dashboard"])

print("\nGit local repository initialized and files committed successfully!")
