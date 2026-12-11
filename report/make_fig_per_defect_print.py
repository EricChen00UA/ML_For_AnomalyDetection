import sys, pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
root=sys.argv[1]; W=float(sys.argv[2]); R=f"{root}/results/metal_nut"
plt.rcParams.update({"font.size":7})
models=["pca","kmeans","knn","ocsvm","gmm"]; labels=["PCA","k-means","kNN","OC-SVM","GMM"]; defects=["bent","color","flip","scratch"]
fig,axs=plt.subplots(1,2,figsize=(W,W*0.36))
for ax,(e,l) in zip(axs,[("resnet18","ResNet-18"),("vit_b16","ViT-B/16")]):
    P=pd.read_csv(f"{R}/{e}/test/per_defect.csv")
    M=np.array([[P[(P.model==m)&(P.defect_type==d)].auroc_vs_good.item() for m in models] for d in defects])
    ax.imshow(M,cmap="Blues",vmin=0.75,vmax=1.0,aspect="auto")
    for i in range(4):
        for j in range(5):
            ax.text(j,i,f"{M[i,j]:.3f}",ha="center",va="center",fontsize=6.5,color="white" if (M[i,j]-0.75)/0.25>0.55 else "black")
    ax.set_xticks(range(5),labels); ax.set_yticks(range(4),defects if ax is axs[0] else [])
    ax.tick_params(length=0); ax.set_title(l,fontsize=8)
fig.tight_layout(w_pad=0.6); fig.savefig(f"{root}/report/figures/deep_per_defect_auroc_print.png",dpi=400)
