"""Uploads runs/ to Hugging Face: scores, logs and checkpoints. Called by slurm.sh and run.py.
    python hf_upload.py setup   once: asks for the token, creates the repo, remembers both
    python hf_upload.py all     everything that is new or changed, then compares the repo with this folder
    python hf_upload.py backup  on the login node: like due, but only while the last upload failed
    python hf_upload.py due     only runs that passed a step since their last upload (each 10th epoch, a kept checkpoint, a score)
The token is saved where the hf command keeps it (~/.cache/huggingface), never in this folder. Repo: <account>/bitssl-cluster-runs, or
HF_REPO=name/repo. In uploaded text the folder and user names of this machine are replaced.
"""
import fcntl, getpass, glob, json, os, shutil, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = f"{ROOT}/runs"
HF = f"{RUNS}/.hf"
SKIP = (".part", ".tmp", "lock", "alive.json", "progress.json", "hf.log")


def load(p, default):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save(p, x):
    tmp = f"{p}.{os.uname().nodename}.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(x, f, indent=1)
    os.replace(tmp, p)


def say(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def local():
    """{path in the repo: (size, mtime)} of everything worth keeping."""
    out = {}
    for p in glob.glob(f"{RUNS}/**", recursive=True):   # leaves out hidden folders such as .hf
        if os.path.isfile(p) and not p.endswith(SKIP):
            s = os.stat(p)
            out[os.path.relpath(p, RUNS)] = [s.st_size, s.st_mtime_ns]
    return out


def step_of(run):
    """Changes when the run passes a step. None while the epoch's checkpoint is still being written."""
    d = f"{RUNS}/{run}"
    try:
        with open(f"{d}/log.jsonl") as f:
            ep = json.loads(f.read().strip().split("\n")[-1])["ep"] + 1
        if os.path.getmtime(f"{d}/ckpt.pt") < os.path.getmtime(f"{d}/log.jsonl"):
            return None
    except (OSError, ValueError, IndexError):
        return None
    kept = sorted(os.path.relpath(p, d) for p in glob.glob(f"{d}/ckpt_ep*.pt") + glob.glob(f"{d}/probe_ep*/probe.json"))
    return [ep // 10 * 10, *kept]


def upload(api, repo, files, now, msg):
    """One commit. Checkpoints go in as hard links (they are only ever replaced, never rewritten), text as a cleaned copy."""
    user, home = getpass.getuser(), os.path.expanduser("~")
    with tempfile.TemporaryDirectory(dir=HF) as t:
        for f in files:
            src, dst = f"{RUNS}/{f}", f"{t}/{f}"
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if f.endswith((".json", ".jsonl", ".log")):
                with open(src, errors="replace") as a, open(dst, "w") as b:
                    b.write(a.read().replace(ROOT, ".").replace(home, "~").replace(user, "user"))
            else:
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy(src, dst)
        with open(f"{t}/scores.txt", "w") as b:
            b.write(subprocess.run([sys.executable, f"{ROOT}/dash.py", "--once"], capture_output=True, text=True).stdout.replace(user, "user"))
        with open(f"{t}/README.md", "w") as b:   # the repo's front page: which folder is which experiment
            b.write("# BitDINO experiments\n\nScores: `scores.txt`.\n\n| Experiment | Folder | What it is |\n|---|---|---|\n" +
                    "".join(f"| **{e['name']}** | `{e['folder']}` | {e['about']} |\n" for e in load(f"{ROOT}/experiments.json", [])))
        api.upload_folder(repo_id=repo, folder_path=t, commit_message=msg)
    up = load(f"{HF}/uploaded.json", {})
    up.update({f: now[f] for f in files})
    save(f"{HF}/uploaded.json", up)


def main(mode):
    from huggingface_hub import HfApi, get_token, login
    os.makedirs(HF, exist_ok=True)
    api = HfApi()
    if mode == "setup":
        name = None
        if get_token():
            try:
                name = api.whoami()["name"]
            except Exception as e:
                print("The saved Hugging Face login doesn't work:", str(e).split("\n")[0])
            if name and input(f"This machine is already logged in to Hugging Face as {name}. Use it? [Y/n] ").strip().lower().startswith("n"):
                name = None
        while not name:
            tok = getpass.getpass("Hugging Face token with WRITE access (huggingface.co/settings/tokens). It stays hidden while you paste: ").strip()
            if not tok:
                sys.exit("No token given. Nothing was uploaded.")
            try:
                name = api.whoami(token=tok)["name"]
                login(token=tok, skip_if_logged_in=False)
            except Exception as e:
                name = None
                print("That didn't work:", str(e).split("\n")[0])
        repo = os.environ.get("HF_REPO") or f"{name}/bitssl-cluster-runs"
        api = HfApi()
        try:
            api.create_repo(repo, private=False, exist_ok=True)
        except Exception as e:
            sys.exit(f"Logged in as {name}, but can't create or open {repo}. Does the token have WRITE access?\n{e}")
        old = load(f"{HF}/config.json", {}).get("repo")
        if old != repo:   # another repo starts from nothing
            for f in ("uploaded.json", "steps.json"):
                if os.path.exists(f"{HF}/{f}"):
                    os.remove(f"{HF}/{f}")
        save(f"{HF}/config.json", dict(repo=repo))
        print(f"Logged in as {name}. Uploads go to https://huggingface.co/{repo} (public)")
        return
    repo = load(f"{HF}/config.json", {}).get("repo")
    if not repo:
        sys.exit("Not set up. Run: bash slurm.sh upload")
    if mode == "backup":
        if load(f"{HF}/status.json", {}).get("ok", True):
            return
        mode = "due"
    lock = open(f"{HF}/lock", "w")   # one upload at a time; the periodic one just comes back later
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | (fcntl.LOCK_NB if mode == "due" else 0))
    except BlockingIOError:
        return
    except OSError:   # a file system without locks
        pass

    runs = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{RUNS}/*/log.jsonl"))
    steps, done = {r: step_of(r) for r in runs}, load(f"{HF}/steps.json", {})
    if mode == "due":
        runs = [r for r in runs if steps[r] and steps[r] != done.get(r)]
        if not runs:
            return
    now, up = local(), load(f"{HF}/uploaded.json", {})
    new = [f for f in now if now[f] != up.get(f)]
    small = [f for f in new if not f.endswith(".pt") and (mode == "all" or "/" not in f or f.split("/")[0] in runs)]
    if small:   # first, so the scores are safe within seconds
        say(f"uploading scores and logs: {len(small)} files")
        upload(api, repo, small, now, "scores and logs: " + ", ".join(runs))
    for r in runs + ["overfit"] * (mode == "all" and os.path.isdir(f"{RUNS}/overfit")):   # overfit: slurm.sh overfit, no training log
        big = [f for f in new if f.endswith(".pt") and f.startswith(r + "/")]
        if big:
            say(f"uploading {r}: {len(big)} files, {sum(now[f][0] for f in big) / 1e9:.1f} GB")
            upload(api, repo, big, now, f"{r}: checkpoints" + (f", epoch {steps[r][0]}" if steps.get(r) else ""))
        if steps.get(r):
            done = load(f"{HF}/steps.json", {})
            done[r] = steps[r]
            save(f"{HF}/steps.json", done)
        say(f"{r} uploaded" + (f", epoch {steps[r][0]}" if steps.get(r) else ""))
    if mode == "all":
        there = {f.path: f.size for f in api.list_repo_tree(repo, recursive=True) if hasattr(f, "size")}
        bad = [f for f in now if f not in there or f.endswith(".pt") and there[f] != now[f][0]]
        if bad:
            sys.exit(f"NOT COMPLETE, {len(bad)} files are missing or differ: {', '.join(bad[:5])}\nRun it again.")
        say(f"ALL UPLOADED AND CHECKED: {len(now)} files, {sum(v[0] for v in now.values()) / 1e9:.1f} GB")
        print(f"https://huggingface.co/{repo}")
    save(f"{HF}/status.json", dict(t=time.time(), ok=True))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    try:
        main(mode)
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run it again to continue.")
    except Exception as e:   # a failed upload must be visible, and never reaches the training
        if os.path.isdir(HF):
            save(f"{HF}/status.json", dict(t=time.time(), ok=False, host=os.uname().nodename, error=f"{type(e).__name__}: {str(e).strip()[:200]}"))
        say(f"UPLOAD FAILED: {type(e).__name__}: {str(e).strip()[:600]}")
        sys.exit(1)
