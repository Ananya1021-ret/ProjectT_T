import pandas as pd
import matplotlib.pyplot as plt
import os


def load_signal(file):

    with open(file) as f:
        lines = f.readlines()

    start = 0
    for i,l in enumerate(lines):
        if "Data:" in l:
            start = i+1
            break

    t=[]
    v=[]

    for l in lines[start:]:
        if ";" not in l:
            continue
        time,val=l.split(";")
        t.append(time.strip())
        v.append(float(val.strip()))

    df=pd.DataFrame({
        "timestamp":pd.to_datetime(t,format="%d.%m.%Y %H:%M:%S,%f"),
        "value":v
    })

    df=df.set_index("timestamp")

    return df


os.makedirs("Visualizations",exist_ok=True)

base_folder="Data"

for participant in os.listdir(base_folder):

    folder=os.path.join(base_folder,participant)

    if not os.path.isdir(folder):
        continue

    print("Processing",participant)

    flow=load_signal(folder+"/nasal_flow.txt")
    thor=load_signal(folder+"/thorac.txt")
    spo2=load_signal(folder+"/spo2.txt")

    fig,ax=plt.subplots(3,1,figsize=(12,8))

    ax[0].plot(flow.index,flow["value"])
    ax[0].set_title("Nasal Airflow")

    ax[1].plot(thor.index,thor["value"])
    ax[1].set_title("Thoracic")

    ax[2].plot(spo2.index,spo2["value"])
    ax[2].set_title("SpO2")

    plt.tight_layout()
    plt.savefig(f"Visualizations/{participant}.pdf")
    plt.close()
    plt.show()