def rslearn_run(*args):
    r = subprocess.run(["rslearn", *args], capture_output=True, text=True)
    print(r.stdout, r.stderr)
    # success returns zero, which renders false
    if r.returncode: raise RuntimeError(f"rslearn {' '.join(args[:2])} exited {r.returncode}:\n{r.stderr[-5000:]}")
    return r
