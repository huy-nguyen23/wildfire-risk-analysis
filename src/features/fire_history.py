import pandas as pd
import config

def fire_days_per_year(verbose=True):
    fires = pd.read_parquet(config.PROCESSED_FILES["fire_weather_landcover"], columns=["grid_id", "date"])
    fires["year"] = pd.to_datetime(fires["date"]).dt.year
    table = fires.groupby(["grid_id", "year"]).size().reset_index(name="fire_days")
    if verbose:
        print(f"Fire days per cell and year: {len(table):,} rows, {table['grid_id'].nunique():,} cells that burned")
    return table

def add_fire_history(table,per_year=None,verbose=True):
    if per_year is None:
        per_year = fire_days_per_year(verbose=False)
    first_year = min(config.PROCESSING_YEARS)

    previous = per_year.copy()
    previous["year"] = previous["year"] + 1          
    previous = previous.rename(columns={"fire_days": "past_fire_days"})

    result = table.drop(columns=["past_fire_days"], errors="ignore")
    result = result.merge(previous, on=["grid_id", "year"], how="left")
    result["past_fire_days"] = result["past_fire_days"].fillna(0)
    result.loc[result["year"] == first_year, "past_fire_days"] = float("nan")

    if verbose:
        known = result["past_fire_days"].notna()
        print(f"Added past_fire_days (fire days of the cell in the year before): "
              f"{known.sum():,} rows; {(~known).sum():,} rows of {first_year} have no history")
    return result
    
    
    
    


    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    