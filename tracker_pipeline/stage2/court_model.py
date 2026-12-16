def template_spec(name):
    if name in ("custom", "custom_reference_half_court_v1"):
        from . import custom_court
        return {"model": custom_court.MODEL, "landmarks": custom_court.LANDMARKS,
                "annotation_landmarks": custom_court.ANNOTATION_LANDMARKS,
                "point": custom_court.canvas_point, "image": custom_court.court_image,
                "units": "relative_court_width", "label": "CUSTOM COURT (RELATIVE)",
                "fields": ["court_x_relative", "court_y_relative"],
                "assumption": "Custom sketch proportions; actual court dimensions unverified"}
    raise ValueError(f"Unknown court template: {name}")
