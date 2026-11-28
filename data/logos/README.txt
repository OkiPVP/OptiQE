Institution logos for the About tab.

Drop the image files here. The file name does not have to be exact: any image
whose name contains one of these keywords is picked up, so a logo can be kept
under the name the institution published it with.

    IFW Dresden                       keyword "ifw" or "leibniz"
                                      (e.g. IFW_Logo_EN.svg)
    Universidad Nacional del Comahue, keyword "probien", "unco" or "comahue"
    PROBIEN CONICET institute         (uncomahue_probien.jpg, the combined
                                      CONICET / PROBIEN / Comahue logo)
    REC² Cluster of Excellence       keyword "rec2" or "responsible"
                                      (e.g. Rec2-Logo_RGB.png, TU Dresden's file)
    Fundación Williams                keyword "williams"
                                      (fundacion_williams.png, the foundation's wordmark)

.png, .jpg, .jpeg, .svg, .svgz and .webp are all accepted.

This folder is read at startup and takes priority over the copy bundled inside
the executable, so a logo can be replaced without rebuilding. Put it next to
the OptiQE executable.

Until a file is present the About tab shows a labelled placeholder naming the
file it is looking for. Nothing else is affected.

Aspect ratio does not matter. Each logo is scaled into a common box, so a wide
wordmark and a square emblem come out at the same visual weight.
