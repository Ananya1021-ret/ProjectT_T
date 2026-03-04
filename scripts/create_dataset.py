import pandas as pd
import numpy as np
import argparse
import os
from pathlib import Path
from scipy.signal import butter, filtfilt


#signal
def load_signal(file):

    with open(file) as f:
        lines = f.readlines()

    start = 0
    for i, l in enumerate(lines):
        if "Data:" in l:
            start = i + 1
            break

    timestamps = []
    values = []

    for l in lines[start:]:

        if ";" not in l:
            continue

        time, val = l.split(";")

        timestamps.append(time.strip())
        values.append(float(val.strip()))

    df = pd.DataFrame({
        "timestamp": pd.to_datetime(
            timestamps,
            format="%d.%m.%Y %H:%M:%S,%f"
        ),
        "value": values
    })

    df = df.set_index("timestamp")

    return df


#loading events
def load_events(file):

    with open(file) as f:
        lines = f.readlines()

    start = 0
    for i, l in enumerate(lines):
        if "Data:" in l:
            start = i + 1
            break

    events = []

    for l in lines[start:]:

        if ";" not in l:
            continue

        parts = l.split(";")
 
        times = parts[0].strip()
        label = parts[-2].strip()

        if "-" in times:
            start_time, end_time = times.split("-")
        else:
            start_time = times
            end_time = times


        if " " not in end_time:
            date_part = start_time.split(" ")[0]
            end_time = date_part + " " + end_time

        events.append({
            "start": pd.to_datetime(start_time, dayfirst=True),
            "end": pd.to_datetime(end_time, dayfirst=True),
            "label": label
        })

    return pd.DataFrame(events)


#filter
def bandpass(signal, fs):

    low = 0.17
    high = 0.4

    nyq = 0.5 * fs

    b, a = butter(4, [low / nyq, high / nyq], btype="band")

    return filtfilt(b, a, signal)


#label window
def label_window(start, end, events):

    for _, e in events.iterrows():

        overlap = min(end, e["end"]) - max(start, e["start"])

        if overlap.total_seconds() > 15:
            return e["label"]

    return "Normal"


#processing
def process_participant(folder):

    print("Processing:", folder.name)

    flow = load_signal(folder/"nasal_flow.txt")
    thor = load_signal(folder/"thorac.txt")
    spo2 = load_signal(folder/"spo2.txt")

    breathing_events = load_events(folder/"flow_events.txt")
    sleep_events = load_events(folder/"sleep.txt")

    #filter breathing band
    flow["value"] = bandpass(flow["value"], 32)
    thor["value"] = bandpass(thor["value"], 32)

    dataset = []

    start = flow.index.min()
    end = flow.index.max()

    current = start

    while current + pd.Timedelta(seconds=30) <= end:

        w_end = current + pd.Timedelta(seconds=30)

        flow_seg = flow.loc[current:w_end]["value"]
        thor_seg = thor.loc[current:w_end]["value"]
        spo2_seg = spo2.loc[current:w_end]["value"]

        breathing_label = label_window(current, w_end, breathing_events)
        sleep_label = label_window(current, w_end, sleep_events)

        dataset.append({
            "flow_mean": flow_seg.mean(),
            "flow_std": flow_seg.std(),
            "thor_mean": thor_seg.mean(),
            "thor_std": thor_seg.std(),
            "spo2_mean": spo2_seg.mean(),
            "spo2_std": spo2_seg.std(),
            "breathing_label": breathing_label,
            "sleep_label": sleep_label
})

        
        current += pd.Timedelta(seconds=15)

    return dataset



def main(in_dir, out_dir):

    dataset = []

    for p in os.listdir(in_dir):

        folder = Path(in_dir) / p

        if not folder.is_dir():
            continue

        data = process_participant(folder)

        dataset.extend(data)

    df = pd.DataFrame(dataset)

    os.makedirs(out_dir, exist_ok=True)

    breathing_df = df.drop(columns=["sleep_label"])
    sleep_df = df.drop(columns=["breathing_label"])

    breathing_df.rename(columns={"breathing_label":"label"}, inplace=True)
    sleep_df.rename(columns={"sleep_label":"label"}, inplace=True)

    breathing_df.to_csv(f"{out_dir}/breathing_dataset.csv", index=False)
    sleep_df.to_csv(f"{out_dir}/sleep_stage_dataset.csv", index=False)

    print("Dataset saved.")



if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("-in_dir", required=True)
    parser.add_argument("-out_dir", required=True)

    args = parser.parse_args()

    main(args.in_dir, args.out_dir)