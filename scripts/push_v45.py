import time
import subprocess
import sys

print('Pushing kaggle_v45_kernel...')
for attempt in range(1, 5):
    try:
        res = subprocess.run(['kaggle', 'kernels', 'push', '-p', 'kernels/history/kaggle_v45_kernel'], 
                             capture_output=True, text=True, check=False)
        print(f'[Attempt {attempt}] stdout: {res.stdout.strip()}')
        print(f'[Attempt {attempt}] stderr: {res.stderr.strip()}')
        if res.returncode == 0 and 'successfully pushed' in res.stdout.lower():
            print('SUCCESSFULLY PUSHED V45 KERNEL!')
            sys.exit(0)
    except Exception as e:
        print(f'[Attempt {attempt}] Error: {e}')
    time.sleep(5)

print('Failed after 4 attempts.')
sys.exit(1)
