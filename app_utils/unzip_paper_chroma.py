import os
import lzma

def ensure_sqlite_file(parent_dirs=None):
    """
    Ensures that the `chroma.sqlite3` file exists.
    If not, decompresses `chroma.sqlite3.xz` to create it.
    """

    if parent_dirs is None:
        # Find all directories within gemini-papers/ directory
        parent_dirs = [os.path.join("gemini-papers", d) for d in os.listdir("gemini-papers")]

    for parent_dir in parent_dirs:
        sqlite_file = os.path.join(parent_dir, "chroma.sqlite3")
        compressed_file = os.path.join(parent_dir, "chroma.sqlite3.xz")

        if os.path.exists(sqlite_file):
            continue#print(f"{sqlite_file} already exists.")
        elif os.path.exists(compressed_file):
            print(f"{sqlite_file} not found. Decompressing {compressed_file}...")
            try:
                with lzma.open(compressed_file, "rb") as f_in:
                    with open(sqlite_file, "wb") as f_out:
                        f_out.write(f_in.read())
                print(f"{sqlite_file} has been successfully decompressed.")
            except Exception as e:
                print(f"Error during decompression: {e}")
        else:
            print(f"Neither {sqlite_file} nor {compressed_file} exists. Cannot proceed.")