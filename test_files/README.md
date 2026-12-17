# Test files for "Upload & update list"

Open the website → **🧊 Cooler Risk** (top menu) → **📤 Upload & update list** (sidebar) → upload any file below.
All files are **sample data** (new coolers the model has never seen). To make them again: `python make_test_files.py`.

| File | What it tests | What you should see |
|---|---|---|
| `01_good_10_coolers.csv` | A small, clean list | 10 coolers: 2 High, 1 Medium, 7 Low |
| `02_big_fleet_1000_coolers.csv` | A big list at once | 1,000 coolers: 121 High, 100 Medium, 779 Low |
| `03_old_neglected_coolers.csv` | Old coolers, not serviced for 200+ days | Mostly risky: 28 High, 8 Medium, 4 Low |
| `04_new_coolers.csv` | New coolers, recently serviced, no repairs | All 40 Low |
| `05_one_area_giaspura.csv` | One area with many power cuts | 60 coolers: 9 High, 7 Medium, 44 Low |
| `06_excel_style_headers.csv` | Typed in Excel: `Age Years` headers, no Cooler ID, mixed capitals | Still works: 15 coolers (IDs ROW-1, ROW-2 …) |
| `07_messy_with_errors.csv` | "five" as an age, a blank, a negative age, an unknown model | Yellow warnings: 3 rows skipped, 1 unknown model; 9 coolers predicted |
| `08_wrong_file_sales.csv` | Wrong file (a sales sheet) | Red error: required columns are missing |
| `09_empty_file.csv` | Header line only | Red error: the file has no rows |

**Good demo pair for the interview:** upload `03` then `04`. The same model says "old and unserviced = risky" and "new and serviced = safe".

## Large files (stress test)

These use exactly the same columns, in the same order, as the website's **Download a template** button.

| File | Where to upload | Rows | What you should see |
|---|---|---|---|
| 10_large_5000_coolers.csv | Cooler Risk → Upload & update list | 5,000 | All predicted in about a second: ~577 High, ~414 Medium, ~4,009 Low |
| 11_huge_10000_coolers.csv | Cooler Risk → Upload & update list | 10,000 | ~1,142 High, ~867 Medium, ~7,991 Low |
| 12_large_2000_with_some_errors.csv | Cooler Risk → Upload & update list | 2,000 | 1,970 predicted; 30 bad rows skipped (line numbers listed); a note about the unknown "Triple door 600 L" |

## Updating the main cooler list

| File | Where | What you should see |
|---|---|---|
| 13_update_20_old_add_15_new.csv | Cooler Risk → 📤 Upload & update list → **Save to the main list** | "15 new coolers to add, 20 existing to update". After saving: 515 coolers, High risk goes down (the 20 old coolers were just serviced). On **📋 Coolers**, type `NEW25` in **Find a cooler** to see the 15 new ones in the list and on the map. |

Any cooler file with a `cooler_id` column can be saved. New IDs are added, existing IDs are updated,
and nothing is deleted. Use **↩️ Reset the cooler list** (bottom of the upload tab) to go back to the original 500.
