<div align="center">
  <h2><strong>FoundDP: Revisiting Weak Disparity Observability in Dual-Pixel Depth Estimation</strong></h2>
  <p>
    <strong>Accepted by ECCV 2026</strong> 🎉 <br>
    <a href="https://github.com/LinYark" target="_blank" rel="noopener noreferrer">Fengchen He</a>*, 
    <a href="https://github.com/MorLin0825" target="_blank" rel="noopener noreferrer">Hao Xu</a>*, 
    Dayang Zhao, 
    Tingwei Quan, 
    Shaoqun Zeng <br>
    * Equal contribution <br>
    HUST, China
  </p>

  <p>
    <a href="https://arxiv.org/abs/2607.01900" target="_blank" rel="noopener noreferrer">
      📚 arXiv
    </a> &nbsp;&nbsp;|&nbsp;&nbsp;
    <a href="docs/papers/FoundDP_paper.pdf" target="_blank" rel="noopener noreferrer">
      📄 Paper
    </a> &nbsp;&nbsp;|&nbsp;&nbsp;
    <a href="docs/papers/FoundDP_supp.pdf" target="_blank" rel="noopener noreferrer">
      🧾 Supp
    </a> &nbsp;&nbsp;|&nbsp;&nbsp;
    <!-- <a href="#" target="_blank" rel="noopener noreferrer">
      📦 Dataset
    </a> &nbsp;&nbsp;|&nbsp;&nbsp; -->
    <!-- <a href="https://xxxxxxxxxxxx" target="_blank" rel="noopener noreferrer"> -->
      🔗 Website
    </a>
  </p>
</div>


## ✍️ TL;DR
**FoundDP** combines **metric dual-pixel depth** with **monocular foundation model priors** for robust depth estimation under weak disparity. It improves both structural fidelity and metric accuracy in challenging DP imaging scenarios.

<div align="center">
  <img src="docs/images/m1.jpg" alt="FoundDP Overview" width="100%">
</div>

## 📦 Dataset

We provide **DPDown70**, the dataset introduced in FoundDP, which consists of two scene categories (`indoors` and `outdoors`), along with a separate `test` set.

For each scene, we provide stereo image pairs captured at two aperture settings (f/4 and f/8), together with their corresponding depth maps. Additionally, near-all-in-focus reference images captured at f/20 are provided for each scene.

The specifications of the provided data are as follows:

| Data Type | File Format | Resolution |
| :--- | :--- | :---: |
| Left Image | `xxx_l.JPG` | 6000 × 4000 |
| Right Image | `xxx_r.JPG` | 6000 × 4000 |
| Depth Map | `xxx.png` (16-bit PNG) | 1200 × 800 |

All depth values are stored in millimeters (mm).


The complete DPDown70 dataset is available for download via Baidu Netdisk:

📦 **Download DPDown70:**

- **Baidu Netdisk:** [DPDown70 Dataset](https://pan.baidu.com/s/1BoM6zu9oPpCJO_c91UtdYA?pwd=54zy)
- **Extraction Code:** `54zy`


## 🤖 Model Checkpoints

We provide the trained model checkpoints on both the **DPDown70** and **NYU** datasets.

| Dataset | Available Checkpoints | Download | Extraction Code |
| :--- | :--- | :---: | :---: |
| DPDown70 | DDE, DG | [Baidu Netdisk](https://pan.baidu.com/s/1Qv7qb6_hNdPxXTK9SK29dA?pwd=6kh6) | `6kh6` |
| NYU | DDE, DDE+SR, DDE+SR+DG, DDE+SR+DG+ViTR | [Baidu Netdisk](https://pan.baidu.com/s/1eE7io4MsufMsMBG7YPtpxw?pwd=dvyb) | `dvyb` |

**Note:** For DPDown70, we only release the checkpoints for DDE and DG, as we empirically observe that SR and ViT Refinement (ViTR) provide only marginal performance improvements on this dataset. Interested users can train these modules following the methodology described in our paper and using the released code.

# 🛠️ Code & Dataset Release Plan
- ✅ Paper available on arXiv with citation examples
- 🚧 Open-source FoundDP in stages:
  - [ ] Demo
  - [ ] Dataset
  - [ ] Full source code
- 🔐 Full code will be released **after the paper is officially published**



## Citations
We appreciate a star ⭐ if you'd like to follow future updates.
If you find it useful, please consider citing our paper:
```bibtex
@article{he2026founddp,
  title={FoundDP: Revisiting Weak Disparity Observability in Dual-Pixel Depth Estimation},
  author={He, Fengchen and Xu, Hao and Zhao, Dayang and Quan, Tingwei and Zeng, Shaoqun},
  journal={arXiv preprint arXiv:2607.01900},
  year={2026}
}
```

## Acknowledgments
This work was supported by National Natural Science Foundation of China (Grant No. 32471146) and the project N20240194. The authors thank Echossom, Miya, and Xinge for valuable discussions and assistance.

---
## Lastly
If you are also interested in exploring structural parameters of dual-pixel sensors from other cameras, or in conducting further optical simulations on quad-pixel structures, you are always welcome to contact [us](https://github.com/LinYark).

<!-- 🤔 Btw, We are seeking help from any engineer familiar with Dual/Quad-Pixel sensors. (⚡plz contact [us](https://github.com/LinYark), crying⚡). -->

