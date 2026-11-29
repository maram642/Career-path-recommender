# CareerPath AI UI Redesign Specification

## Reference status

The reference screenshot was not available in the workspace or current message, so a
pixel-level match cannot be claimed. The current implementation uses an explicitly
fallback visual direction and should be compared with the reference once it is supplied.

## Fallback design direction

- **Atmosphere:** polished research-to-product workspace; calm, credible, and technical
  without looking like a default Streamlit dashboard.
- **Palette:** deep navy navigation, soft cool-gray canvas, white surfaces, indigo
  actions, and teal graph/coverage accents.
- **Navigation:** persistent branded sidebar with six named destinations and a visible
  local inference status.
- **Typography and spacing:** system sans-serif hierarchy, generous page gutters, and a
  consistent rounded-card system with restrained shadows.
- **Page structure:** prominent overview hero, guided recommendation workspace, ranked
  results, definition-led skill-gap analysis, evidence-first evaluation, and structured
  methodology content.
- **Data visual language:** Plotly charts use local model outputs and actual graph
  relations. Predicted model compatibility is explicitly distinguished from recorded
  ESCO edges; unavailable evaluation results are not replaced with sample values.
- **Responsive behavior:** Streamlit's fluid column layout, wrapping skill tags, and CSS
  breakpoints reduce gutters and card padding on smaller viewports.
