import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from research.generative_flow.interface import ENDPOINT_CORRECTION_BPD


ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/"mnist_band_learning_curves.png"
FUSION_RECOGNITION={500:"mnist_band_rotation_recognition_500.json",1500:"mnist_band_fusion_recognition_matched_1500.json",
                    3000:"mnist_band_fusion_recognition_3000.json",4000:"mnist_band_fusion_recognition.json"}
ROTATION_RECOGNITION={500:"mnist_band_rotation_recognition_500.json",1500:"mnist_band_rotation_recognition_matched_1500.json",
                       3000:"mnist_band_rotation_recognition_3000.json",4000:"mnist_band_rotation_recognition_4000.json"}
DENSE_RECOGNITION={500:"mnist_coarse_band_attention_recognition_500.json",1500:"mnist_coarse_band_attention_recognition_1500.json",
                   3000:"mnist_coarse_band_attention_recognition_3000.json"}
RUNS=(("Fusion content","band_fusion_content_metrics.json","band_fusion_content",FUSION_RECOGNITION,"#d55e00","o","-"),
      ("Fusion position-only","band_fusion_position_metrics.json","band_fusion_position",FUSION_RECOGNITION,"#009e73","s","--"),
      ("Cross-band rotation","band_rotation_cross_metrics.json","band_rotation_cross",ROTATION_RECOGNITION,"#0072b2","^","-"),
      ("Detail-only rotation","band_rotation_detail_metrics.json","band_rotation_detail",ROTATION_RECOGNITION,"#a56092","v","--"),
      ("Dense coarse-band attention","coarse_band_attention_content_metrics.json","coarse_band_attention_content",DENSE_RECOGNITION,"#965900","D","-"))


def load(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))


def main():
    figure,(density,recognition)=plt.subplots(1,2,figsize=(10,4.7))
    parent_bpd=load("band_rotation_early_validation.json")["parent_5000"]["mean_bpd"]
    parent_recognition=load("mnist_band_fusion_recognition.json")["models"]["band_calibrated"]["confident_fraction"]["mean"]
    density.axhline(parent_bpd,color="#505050",linestyle=":",label="Calibrated parent")
    recognition.axhline(100*parent_recognition,color="#505050",linestyle=":")
    for label,history,key,records,color,marker,linestyle in RUNS:
        rows=load(history)
        mini=[row for row in rows if "training_bpd" in row]
        valid=[row for row in rows if "validation_bpd" in row]
        density.plot([row["step"] for row in mini],[row["training_bpd"]+ENDPOINT_CORRECTION_BPD for row in mini],
                     color=color,alpha=.19,linewidth=.9)
        density.plot([row["step"] for row in valid],[row["validation_bpd"]+ENDPOINT_CORRECTION_BPD for row in valid],
                     color=color,marker=marker,linestyle=linestyle,markersize=4,linewidth=1.6,label=label)
        steps=[]
        rates=[]
        for step,record in records.items():
            model=load(record)["models"].get(key)
            if model is not None:
                steps.append(step)
                rates.append(100*model["confident_fraction"]["mean"])
        recognition.plot(steps,rates,color=color,marker=marker,linestyle=linestyle,markersize=5,linewidth=1.5)
    density.set(title="Likelihood",ylabel="Bits per dimension")
    recognition.set(title="Unconditional Gaussian samples",ylabel="Samples above 90% digit confidence (%)",ylim=(24,32))
    for axis in (density,recognition):
        axis.set(xlabel="Additional optimizer updates",xlim=(0,4100),xticks=(0,1000,2000,3000,4000))
        axis.grid(axis="y",alpha=.22)
        axis.spines[["right","top"]].set_visible(False)
    figure.suptitle("MNIST wavelet attention continuations",fontsize=14)
    handles,labels=density.get_legend_handles_labels()
    figure.legend(handles,labels,ncols=3,loc="lower center",bbox_to_anchor=(.5,.053),frameon=False,fontsize=9)
    figure.text(.5,.03,"Faint lines show mean training loss over 100 updates. Each recognition checkpoint uses 2,048 fixed draws.",
                ha="center",fontsize=8,color="#505050")
    figure.tight_layout(rect=(0,.16,1,.95))
    figure.savefig(OUTPUT,dpi=165)
    plt.close(figure)


if __name__=="__main__":
    main()
