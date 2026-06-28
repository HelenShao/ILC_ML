# Git Branch Management Notes - Detailed Steps

## Complete Workflow (Recommended)

Here's the complete workflow for branch management:

```bash
# 1. Clone repository
git clone https://github.com/HelenShao/desktop-tutorial.git

# 2. Create new branch
git checkout -b <branch-name>

# 3. Switch to branch (if already created)
git switch <branch-name>

# 4. Make and edit files
# ... your work here ...

# 5. Add files to staging
git add <filename>  # or git add . for all files

# 6. Commit your changes
git commit -m "Add your changes here"

# 7. Push branch to remote (first time)
git push -u origin <branch-name>

# 8. Switch back to main
git switch main

# 8.5. Always pull before merging to avoid conflicts
git pull origin main
# Run git status. # If it says "Your branch is behind", then pull

# 9. Merge branch into main
git merge <branch-name>

# 10. Push merged main to remote
git push origin main
```

## Initial Situation
```bash
git clone https://github.com/borisbolliet/ResearchComputing.git
```

- **Repository**: `/scratch/gpfs/hshao/ILC_ML/ResearchComputing/docs/material`
- **Problem**: Created a new local branch `branch-test` with staged changes, but Git pull failed due to no tracking information

## Step-by-Step Resolution

### 1. Navigate to Repository
```bash
cd /scratch/gpfs/hshao/ILC_ML/ResearchComputing/docs/material
```

### 2. Check Current Status
```bash
git status
```
**Output**: On branch `branch-test` with staged file `branch-test-change.py`

### 3. Identify Available Branches
```bash
git branch -a
```
**Available branches**:
- Local: `branch-test` (current), `main`
- Remote: `origin/main`

### 4. Push New Branch to Remote and Set Up Tracking
```bash
# git switch -c branch-test
git push -u origin branch-test
```
**What this does**:
- `-u` flag sets up tracking between local and remote branch
- Creates `origin/branch-test` on remote repository
- Establishes upstream tracking relationship
- New branch is copy of main (published version of repo) where you can make changes and play around

### 5. Verify Success
```bash
git status
```
**Expected output**: "Your branch is up to date with 'origin/branch-test'"

### 6. Commit Staged Changes
```bash
git commit -m "Add branch-test-change.py"
```
- To save changes

### 7. Verify Commit History
```bash
git log --oneline -5
```

## Key Commands Summary

| Command | Purpose | When to Use |
|---------|---------|-------------|
| `git push -u origin <branch-name>` | Push new branch and set up tracking | Creating new branches |
| `git branch -a` | List all local and remote branches | Check available branches |
| `git status` | Check current branch and staged changes | Before/after operations |
| `git log --oneline -5` | View recent commit history | Verify commits |

## Common Scenarios and Solutions

### Scenario 1: New Local Branch Without Remote Tracking
**Problem**: `git pull` fails with "no tracking information"
**Solution**: `git push -u origin <branch-name>`

### Scenario 2: Check Repository Online
**URLs**:
- Main repo: `https://github.com/HelenShao/ResearchComputing`
- Specific branch: `https://github.com/HelenShao/ResearchComputing/tree/branch-test`
- Create PR: `https://github.com/HelenShao/ResearchComputing/pull/new/branch-test`

### Scenario 3: Verify Branch Tracking
**Command**: `git status`
**Good output**: "Your branch is up to date with 'origin/branch-name'"

## Important Notes
- Always use `-u` flag when pushing new branches to set up tracking
- The `-u` flag is equivalent to `--set-upstream`
- Once tracking is established, `git pull` and `git push` work without specifying remote/branch
- GitHub automatically suggests creating pull requests for new branches

## Repository Structure
```
/scratch/gpfs/hshao/ILC_ML/ResearchComputing/docs/material/
├── .git/                    # Git repository
├── branch-test-change.py    # Your new file
└── [other files]
```

## Error Messages and Solutions

### Error: "There is no tracking information for the current branch"
**Cause**: New local branch without remote tracking
**Solution**: `git push -u origin <branch-name>`

### Error: "Please specify which branch you want to merge with"
**Cause**: No upstream branch configured
**Solution**: Set up tracking with `git push -u origin <branch-name>`

## Best Practices
1. Always check `git status` before and after operations
2. Use descriptive commit messages
3. Set up tracking immediately when creating new branches
4. Verify changes online after pushing
5. Use `git log --oneline` to review recent commits

This workflow ensures proper Git branch management and remote synchronization for collaborative development. 

## When to use `git pull origin main`:

### 1. **Before merging branches** (what we just did)
```bash
git switch main
git pull origin main  # ← Get latest changes from remote
git merge branch-test
```

### 2. **When starting work on main**
```bash
git switch main
git pull origin main  # ← Update your local main
```

### 3. **When others might have pushed changes**
- Before creating new branches
- Before making commits to main
- After someone else might have updated the repository

### 4. **When you see "Your branch is behind"**
```bash
git status
# Shows: "Your branch is behind 'origin/main' by X commits"
git pull origin main  # ← Catch up
```

## When you DON'T need `git pull origin main`:

### ❌ **When you just cloned the repo**
- Fresh clone is already up to date

### ❌ **When you're working on a feature branch**
- Only pull main when you're about to merge

### ❌ **When you just pushed to main**
- Your local main is already current

## Your Updated Workflow:

```bash
<code_block_to_apply_changes_from>
```

## Pro Tips:

**Always pull before merging** to avoid conflicts:
```bash
git switch main
git pull origin main  # ← Get latest remote changes
git merge <your-branch>
```

**Check if you need to pull**:
```bash
git status
# If it says "Your branch is behind", then pull
```

**If you're working alone** on the repo, you might not need to pull as often, but it's still good practice before merging!

Would you like me to update your notes file with this information about when to use `git pull`? 