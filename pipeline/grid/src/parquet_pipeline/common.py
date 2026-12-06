from pathlib import Path
import yaml

CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"
def settings():    
    with CONFIG_PATH.open("r", encoding="utf-8") as f:        
        return yaml.safe_load(f)

def mkdir(path):
    Path(path).mkdir(parents=True, exist_ok=True)

def connect(cfg, read_only=False):
    import duckdb
    con = duckdb.connect(cfg['duckdb_path'], read_only=True) if read_only else duckdb.connect()
    if not read_only:
        con.execute(f"SET memory_limit = '{cfg['memory_limit']}'")
        con.execute(f"SET threads = {int(cfg['threads'])}")
        mkdir(cfg['temp_directory'])
        con.execute("SET temp_directory = ?", [str(cfg['temp_directory'])])
    return con
