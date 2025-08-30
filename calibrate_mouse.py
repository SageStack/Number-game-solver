# File: calibrate_mouse.py (v3)
import pyautogui
import time
import json
import os

print("--- Grid Calibration Tool (v3) ---")
print("This measures a single row of the puzzle grid and saves it to config.json.\n")
print("Tips:\n"
      " • Zoom your game so digits fit comfortably inside cells.\n"
      " • Aim at the exact pixel corners of the FIRST cell (top-left) and the LAST cell (bottom-right) of the FIRST ROW.\n")


def wait_and_capture(prompt, countdown=4):
    print(prompt)
    for s in range(countdown, 0, -1):
        print(f"  capturing in {s}…", end="\r")
        time.sleep(1)
    pos = pyautogui.position()
    print(f"  captured at {pos}           ")
    return pos


while True:
    print("\nStep 1: Move your mouse to the TOP-LEFT corner of the FIRST number cell.")
    topLeft = wait_and_capture(
        "Hold still while we capture the top-left corner.")

    print("\nStep 2: Move your mouse to the BOTTOM-RIGHT corner of the LAST number in that SAME FIRST ROW.")
    bottomRight = wait_and_capture(
        "Hold still while we capture the bottom-right corner.")

    grid_left = int(topLeft.x)
    grid_top = int(topLeft.y)
    grid_width = int(bottomRight.x - topLeft.x)
    single_row_height = int(bottomRight.y - topLeft.y)

    # Sanity checks
    problems = []
    if grid_width <= 0:
        problems.append(
            "Measured width is not positive (did you pick the correct right corner?).")
    if single_row_height <= 0:
        problems.append(
            "Measured row height is not positive (is bottom-right below top-left?).")
    if grid_width < 100:
        problems.append(
            f"Width looks very small ({grid_width}px). Are you zoomed in enough?")
    if single_row_height < 20:
        problems.append(
            f"Row height looks small ({single_row_height}px). Aim for the cell bounds, not the glyph.")

    print("\n--- Proposed calibration ---")
    print(f" left:  {grid_left}")
    print(f" top:   {grid_top}")
    print(f" width: {grid_width}px")
    print(f" row h: {single_row_height}px")

    # Optional preview image
    try:
        os.makedirs("debugging", exist_ok=True)
        preview = pyautogui.screenshot(
            region=(grid_left, grid_top, grid_width, single_row_height))
        preview.save("debugging/calibration_preview.png")
        print("Saved preview: debugging/calibration_preview.png")
        print("✔ Check that the image shows EXACTLY the first row of cells (no extra padding above/below).")
    except Exception as e:
        print(f"(Preview not saved: {e})")

    if problems:
        print("\n⚠ Sanity warnings:")
        for p in problems:
            print(" - " + p)

    ans = input("\nAccept these values? [Y/n] ").strip().lower()
    if ans in ("", "y", "yes"):
        break
    print("Okay, let’s try again.\n")

config_data = {
    "calibrated_left": grid_left,
    "calibrated_top": grid_top,
    "calibrated_width": grid_width,
    "calibrated_row_height": single_row_height
}

try:
    with open('config.json', 'w') as f:
        json.dump(config_data, f, indent=4)
    print("\n--- CALIBRATION COMPLETE ---")
    print("✅ Saved to config.json")
    print("You can now run 's_ocr.py'.")
except Exception as e:
    print("\n--- ERROR ---")
    print(f"Could not save configuration file. Error: {e}")
