# runs the whole project in order: clean -> eda -> model
# run:  python src/run_all.py

import clean_data
import eda
import model

if __name__ == "__main__":
    print("=== 1. cleaning ===")
    clean_data.main()
    print("\n=== 2. eda ===")
    eda.main()
    print("\n=== 3. model ===")
    model.main()
