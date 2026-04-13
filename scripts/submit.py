#!/usr/bin/env python3
"""
Automated submission to delta-judge.com using Selenium.
Usage: python submit.py [solutions/best.txt]
"""

import os
import sys
import time
import re

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options

TASK_URL = "https://delta-judge.com/contests/delta-competition-2026/task/D"
LOGIN_URL = "https://delta-judge.com/login"

_driver = None  # persistent driver for reuse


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
    driver.implicitly_wait(3)
    return driver


def get_driver():
    """Get or create a persistent driver session."""
    global _driver
    if _driver is not None:
        try:
            _driver.current_url  # test if session is alive
            return _driver, False
        except Exception:
            try: _driver.quit()
            except: pass
            _driver = None

    _driver = create_driver()
    return _driver, True


def login(driver):
    env = load_env()
    email = env.get('USER', '')
    password = env.get('PASSWORD', '')

    driver.get(LOGIN_URL)
    WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.ID, "email")))
    driver.find_element(By.ID, "email").send_keys(email)
    driver.find_element(By.ID, "password").send_keys(password)

    # Click Sign In
    btns = driver.find_elements(By.TAG_NAME, "button")
    for btn in btns:
        if 'sign in' in btn.text.strip().lower():
            btn.click()
            break

    # Wait for redirect (login success)
    time.sleep(3)
    return 'login' not in driver.current_url.lower()


def get_all_scores(driver):
    """Extract all delay scores from the page."""
    page = driver.page_source
    matches = re.findall(r'Delay[:\s]*([0-9,]+)', page)
    return [int(m.replace(',', '')) for m in matches]


def submit_solution(driver, solution_path):
    """Submit solution and return the judge's delay score."""
    driver.get(TASK_URL)
    time.sleep(3)

    # Get initial scores to detect when new result appears
    initial_scores = get_all_scores(driver)
    initial_count = len(initial_scores)

    # Scroll to submit area
    driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
    time.sleep(1)

    # Click File Upload tab - use WebDriverWait
    try:
        WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.XPATH,
                "//*[contains(text(),'File Upload')]")))
        fu = driver.find_element(By.XPATH, "//*[contains(text(),'File Upload')]")
        fu.click()
        time.sleep(1)
    except Exception as e:
        print(f"  Warning: File Upload tab issue: {e}")
        # Try scrolling up to the submit section
        driver.execute_script("""
            var el = document.querySelector('button');
            if (el) el.scrollIntoView();
        """)
        time.sleep(1)

    # Find file input
    file_inputs = driver.find_elements(By.CSS_SELECTOR, "input[type='file']")
    if not file_inputs:
        # Make hidden file inputs visible
        driver.execute_script("""
            document.querySelectorAll('input[type="file"]').forEach(function(el) {
                el.style.display = 'block';
                el.style.opacity = '1';
                el.style.position = 'relative';
            });
        """)
        time.sleep(1)
        file_inputs = driver.find_elements(By.CSS_SELECTOR, "input[type='file']")

    if not file_inputs:
        print("  ERROR: No file input found!")
        driver.save_screenshot("/tmp/submit_error.png")
        return None

    abs_path = os.path.abspath(solution_path)
    file_inputs[0].send_keys(abs_path)
    time.sleep(1)

    # Click Submit button
    btns = driver.find_elements(By.TAG_NAME, "button")
    submitted = False
    for btn in btns:
        if btn.text.strip().lower() == 'submit':
            btn.click()
            submitted = True
            break
    if not submitted:
        print("  ERROR: No submit button found!")
        return None

    # Wait for new result
    for attempt in range(30):
        time.sleep(3)
        current_scores = get_all_scores(driver)
        if len(current_scores) > initial_count:
            # New result appeared
            return current_scores[0]  # First score is the latest

        # Check for completion status
        page = driver.page_source
        m = re.search(r'Completed.*?Delay[:\s]*([0-9,]+)', page, re.DOTALL)
        if m and attempt >= 2:
            return int(m.group(1).replace(',', ''))

    # Fallback
    scores = get_all_scores(driver)
    return scores[0] if scores else None


_logged_in = False

def submit(solution_path):
    """Submit a solution and return the judge's delay score."""
    global _logged_in
    driver, is_new = get_driver()

    if is_new or not _logged_in:
        ok = login(driver)
        if not ok:
            print("  Login failed!")
            return None
        _logged_in = True

    try:
        score = submit_solution(driver, solution_path)
        return score
    except Exception as e:
        print(f"  Submit error: {e}")
        # Reset driver on error
        _logged_in = False
        global _driver
        try: _driver.quit()
        except: pass
        _driver = None
        return None


def cleanup():
    """Clean up the driver."""
    global _driver, _logged_in
    if _driver:
        try: _driver.quit()
        except: pass
        _driver = None
    _logged_in = False


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "solutions/best.txt"
    print(f"Submitting {path}...")
    score = submit(path)
    if score is not None:
        print(f">>> DELAY SCORE: {score}")
    else:
        print(">>> Could not get score")
    cleanup()
