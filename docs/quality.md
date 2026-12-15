# Checking a cutout

## What the filter does

The Mac path runs two Apple Vision requests. A person mask anchors the subject. A foreground instance mask contributes detail where it overlaps the person. A shot survey separates cuts. The optional furniture pass follows a supporting chair or sofa and joins the masks along their shared seam.

The portable CPU path uses RF-DETR Seg Nano to find people in every frame. A narrow replicated border keeps the model from fading out a person cropped by the frame. The tool removes that border before it filters the mask. The optional seat survey checks contact over short windows of up to 16 samples. It has no body pose check. A chair may appear or disappear when the evidence changes between windows.

A short motion-aligned pass and a longer colour-weighted pass reduce intermittent holes. Only nearby frames use optical flow in the longer pass. Its more distant samples compare colours at fixed coordinates. To reduce pale or dark fringes, both cutout paths also estimate local foreground and background colours and reduce uncertain coverage where pixels match the background. The fringe correction leaves fully opaque pixels intact.

The final filter, also available on its own as `stabilize`, compares the previous and next masks at pixels that change. Motion estimates must map back near the starting point. A colour check at full resolution protects details that can disappear in a reduced image. A median rejects short outliers. Two more frames help distinguish a two-frame dropout from an alternating pattern. The calculation uses the input masks as evidence, so an earlier correction cannot propagate indefinitely.

The filter estimates 8-bit coverage. ProRes stores the result at higher precision but cannot restore lost information. This is an offline workflow. For the array API, start a new iterator at every known shot change. The built-in change detector can miss similar cuts and gradual transitions.

## Reading the report

```sh
edgeout review "speaker-alpha.mov"
```

The scanner reduces the longer side to at most 480 pixels and looks for opacity that jumps above both neighbours or falls below both by at least 64 levels out of 255. It counts that pixel only if the luma changes by at most four levels from each neighbour.

| Field | Meaning |
| --- | --- |
| `frames`, `fps` | Number of decoded frames and rate as a rational string |
| `analysis_size` | Width and height of the reduced image |
| `spikes` | Total pixel reversals, including small groups |
| `flagged_frames` | Frames with at least 12 reversals or 0.02% of the image, whichever threshold is larger |
| `peaks` | Up to ten candidates spaced over 0.45 seconds apart, ordered by time |
| `frame`, `seconds` | Zero-based frame index and timestamp within the clip |
| `x`, `y`, `pixels` | Centre of the densest patch as fractions from the top left, plus the count for the entire frame |

Compare scores only for the same clip, timing and analysis size. A persistent hole, an unwanted chair, or a completely empty mask can score zero. Real hand movements can trigger flags, especially against similar colours. Look at hair, sleeves, fingers, fast motion, furniture seams and cuts in motion. Test the composite on contrasting colours.

## Known limits

- Occluded limbs, transparent fabric, flyaway hair and heavy motion blur may need manual correction. A model that missed the subject for an entire shot cannot be repaired with temporal filtering.
- The seat pass is a heuristic intended for a single speaker. It samples at roughly 0.6-second intervals. Several people, a camera move or a nearly hidden seat can confuse it.
- The video commands expect square pixels and CFR SDR Rec. 709. If frame-rate metadata disagrees, normalize a copy first. Handle HDR conversion in a colour-managed editor. Use AAC or PCM for the first audio track if another codec cannot be copied into MOV.
- Processing happens locally. Transparent colour channels and audio can retain sensitive material. The tool is for compositing, not redaction.

## Model and research notes

The [RF-DETR Seg Nano checkpoint](https://huggingface.co/Roboflow/rf-detr-seg-nano) is published by Roboflow. The [ONNX conversion](https://huggingface.co/PierreMarieCurie/rf-detr-onnx/blob/94f91976449c187be38e649863e3dadecc312437/rf-detr-seg-nano.onnx) is separate. Its expected SHA-256 is `8d4ee9744d56cbdfe0de410bd248bbc95362c8709926c079e4ff44645f78df6e`. The repository contains no model weights. Consult the respective upstream terms before redistribution.

[Blind Video Temporal Consistency](https://perso.liris.cnrs.fr/nbonneel/consistency/temporalconsistency.pdf) describes using source video to guide the consistency of a processed sequence. [UnFlow](https://arxiv.org/abs/1711.07837) discusses occlusion-aware bidirectional flow. Edge Out uses its own local filtering rules with OpenCV DIS.

Other options include [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) for recurrent human matting, [SAM 2](https://github.com/facebookresearch/sam2) for promptable object tracking, and [MatAnyone 2](https://github.com/pq-yang/MatAnyone2) for human matting. None is bundled or required. Check [MatAnyone 2's terms](https://github.com/pq-yang/MatAnyone2/blob/main/LICENSE.txt) before commercial use. These are research alternatives, not head-to-head benchmark results.
