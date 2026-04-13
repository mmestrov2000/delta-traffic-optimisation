#!/usr/bin/env python3
"""
Batch submit candidates. Logs in ONCE, submits all, collects scores.
Usage: python batch_submit.py [candidate_dir]
"""

import os
import sys
import time
import re
import glob

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.io_utils import parse_solution, write_solution

TASK_URL = "https://delta-judge.com/contests/delta-competition-2026/task/D"
LOGIN_URL = "https://delta-judge.com/login"


def load_env():
    env = {}
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if '=' in line and not line.startswith('#'):
                k, v = line.split('=', 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def create_driver():
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--window-size=1920,1200")
    driver = webdriver.Chrome(options=opts)
    driver.implicitly_wait(5)
    return driver


def login(driver):
    env = load_env()
    driver.get(LOGIN_URL)
    time.sleep(4)

    driver.find_element(By.ID, "email").send_keys(env['USER'])
    driver.find_element(By.ID, "password").send_keys(env['PASSWORD'])

    btns = driver.find_elements(By.TAG_NAME, "button")
    for btn in btns:
        if 'sign in' in btn.text.strip().lower():
            btn.click()
            break
    time.sleep(5)

    # Check for rate limit before login attempt
    page = driver.page_source
    if 'rate limit' in page.lower():
        m = re.search(r'(\d+)\s*seconds', page)
        wait = int(m.group(1)) + 15 if m else 320
        print(f"Rate limited before login. Waiting {wait}s...")
        time.sleep(wait)
        # Retry the whole login
        return login(driver)

    if 'login' in driver.current_url.lower():
        # Check for rate limit after failed attempt
        page = driver.page_source
        if 'rate limit' in page.lower():
            m = re.search(r'(\d+)\s*seconds', page)
            wait = int(m.group(1)) + 15 if m else 320
            print(f"Rate limited. Waiting {wait}s...")
            time.sleep(wait)
            return login(driver)
        # Some other error
        print(f"Login failed. Page snippet: {page[:500]}")
        return False

    logged_in = 'login' not in driver.current_url.lower()
    print(f"Login {'OK' if logged_in else 'FAILED'}: {driver.current_url}")
    return logged_in


def get_all_scores(driver):
    page = driver.page_source
    matches = re.findall(r'Delay[:\s]*([0-9,]+)', page)
    return [int(m.replace(',', '')) for m in matches]


def submit_one(driver, solution_path):
    """Submit a single solution. Returns delay score or None."""
    driver.get(TASK_URL)
    time.sleep(4)

    initial_scores = get_all_scores(driver)
    initial_count = len(initial_scores)

    # Scroll down
    driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
    time.sleep(1)

    # Click File Upload
    try:
        fu_elements = driver.find_elements(By.XPATH, "//*[contains(text(),'File Upload')]")
        if fu_elements:
            fu_elements[0].click()
            time.sleep(1)
    except:
        pass

    # Find file input
    file_inputs = driver.find_elements(By.CSS_SELECTOR, "input[type='file']")
    if not file_inputs:
        driver.execute_script("""
            document.querySelectorAll('input[type="file"]').forEach(function(el) {
                el.style.display='block'; el.style.opacity='1'; el.style.position='relative';
            });
        """)
        time.sleep(1)
        file_inputs = driver.find_elements(By.CSS_SELECTOR, "input[type='file']")

    if not file_inputs:
        print("  No file input found!")
        return None

    file_inputs[0].send_keys(os.path.abspath(solution_path))
    time.sleep(1)

    # Click Submit
    btns = driver.find_elements(By.TAG_NAME, "button")
    for btn in btns:
        if btn.text.strip().lower() == 'submit':
            btn.click()
            break

    # Wait for result
    for attempt in range(25):
        time.sleep(3)

        # Check for completion in submission status
        page = driver.page_source
        m = re.search(r'Completed.*?Delay[:\s]*([0-9,]+)', page, re.DOTALL)
        if m and attempt >= 1:
            return int(m.group(1).replace(',', ''))

        current_scores = get_all_scores(driver)
        if len(current_scores) > initial_count and attempt >= 2:
            return current_scores[0]

    scores = get_all_scores(driver)
    return scores[0] if scores else None


def batch_submit(candidate_dir='candidates'):
    """Submit all candidates and report scores."""
    files = sorted(glob.glob(os.path.join(candidate_dir, '*.txt')))
    if not files:
        print(f"No candidates found in {candidate_dir}/")
        return

    print(f"Found {len(files)} candidates to submit")
    print("Creating driver and logging in...")

    driver = create_driver()
    try:
        if not login(driver):
            print("Login failed!")
            return

        best_score = 999999999
        best_file = None
        results = []

        for i, fpath in enumerate(files):
            name = os.path.basename(fpath)
            print(f"\n[{i+1}/{len(files)}] Submitting {name}...")
            score = submit_one(driver, fpath)
            if score is not None:
                print(f"  => Score: {score}")
                results.append((name, score))
                if score < best_score:
                    best_score = score
                    best_file = fpath
                    print(f"  *** NEW BEST: {score} ***")
            else:
                print(f"  => FAILED to get score")
                results.append((name, None))

        print(f"\n{'='*60}")
        print(f"RESULTS:")
        print(f"{'='*60}")
        for name, score in sorted(results, key=lambda x: x[1] if x[1] else 999999999):
            marker = " <-- BEST" if score == best_score else ""
            print(f"  {name}: {score}{marker}")

        if best_file:
            print(f"\nBest candidate: {best_file} with score {best_score}")
            # Copy best to solutions/best.txt if it's better than current
            import shutil
            current_best_path = 'solutions/best.txt'
            shutil.copy2(best_file, current_best_path)
            os.makedirs('solutions/history', exist_ok=True)
            shutil.copy2(best_file, f'solutions/history/best_{best_score}.txt')
            print(f"Saved to {current_best_path}")

    finally:
        driver.quit()


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else 'candidates'
    batch_submit(d)
