# Times the Vx solver, the Vx cube solver, CaDiCaL, Kissat and treengeling on the same files.
#
#   python3 -I time_solvers.py <out.csv> <rounds> <limit_s> <file list> <input folder> <vx solve>
#       <cadical> <kissat> <treengeling>
#
# Each line of the file list starts with a path under the input folder. Each round and file takes
# the programs in another order. Before each run, the script waits until the CPU is at least 90%
# idle over one second (macOS `top`). It keeps the rows already in <out.csv>, skips the runs that
# they record, and appends the others, so a stopped run can go on.
import csv, os, re, subprocess, sys, time

out, rounds, limit, listing, folder = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5]
vx, cadical, kissat, treengeling = sys.argv[6:10]
# name, command before the file, command after the file, extra environment
PROGS = [
    ('vx-one', [vx], [], {}),
    ('vx-cubes', [vx], [], {'VX_SAT_CUBES': '5', 'VX_SAT_TASKS': '8'}),
    ('cadical', [cadical, '-q', '-n'], [], {}),
    ('kissat', [kissat, '-q', '-n'], [], {}),
    ('treengeling', [treengeling, '-n', '-t', '8'], [], {}),
]
files = [l.split()[0] for l in open(listing) if l.strip()]


def idle():
    t = subprocess.run(['top', '-l', '2', '-n', '0', '-s', '1'], capture_output=True, text=True).stdout
    m = re.findall(r'CPU usage: [\d.]+% user, [\d.]+% sys, ([\d.]+)% idle', t)
    return float(m[-1]) if m else 0.0


def answer_of(name, p):
    if name.startswith('vx'):
        text = p.stdout.strip()
        line = text.splitlines()[-1] if text else 'exit=%d' % p.returncode
        m = re.search(r'answer=(\w+)', line)
        a = m.group(1) if m else 'error'
        if 'model=wrong' in line:
            a = 'wrong'
        return a, line
    s = [l for l in p.stdout.splitlines() if l.startswith('s ')]
    line = (s[-1] if s else '-') + ' exit=%d' % p.returncode
    if s and s[-1] == 's SATISFIABLE' and p.returncode == 10:
        return 'sat', line
    if s and s[-1] == 's UNSATISFIABLE' and p.returncode == 20:
        return 'unsat', line
    return 'error', line


done = set()
if os.path.exists(out):
    for row in csv.DictReader(open(out)):
        done.add((int(row['round']), row['file'], row['program']))
fresh = not os.path.exists(out)
with open(out, 'a', newline='') as f:
    w = csv.writer(f)
    if fresh:
        w.writerow(['round', 'idle', 'load', 'file', 'program', 'answer', 'wall_s', 'line'])
    for r in range(rounds):
        for i, path in enumerate(files):
            k = (i + r) % len(PROGS)
            for name, before, after, extra in PROGS[k:] + PROGS[:k]:
                if (r, os.path.basename(path)[:8], name) in done:
                    continue
                while True:
                    x = idle()
                    if x >= 90.0:
                        break
                    time.sleep(10)
                cnf = os.path.join(folder, path)
                env = dict(os.environ, VX_SAT_CNF=cnf, **extra)
                cmd = before + ([] if name.startswith('vx') else [cnf]) + after
                start = time.time()
                try:
                    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=limit)
                    wall = time.time() - start
                    answer, line = answer_of(name, p)
                except subprocess.TimeoutExpired:
                    wall = time.time() - start
                    answer, line = 'timeout', 'answer=timeout'
                w.writerow([r, x, os.getloadavg()[0], os.path.basename(path)[:8], name, answer, '%.3f' % wall, line])
                f.flush()
