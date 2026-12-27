export type JsonPatchOperation =
  | { op: "add"; path: string; value: unknown }
  | { op: "remove"; path: string }
  | { op: "replace"; path: string; value: unknown }
  | { op: "move"; from: string; path: string }
  | { op: "copy"; from: string; path: string }
  | { op: "test"; path: string; value: unknown };

export type FigureSpecInput = string | Record<string, unknown>;

export interface GeoCoord {
  lon: number;
  lat: number;
}

export interface GeoBounds {
  lon_min: number;
  lon_max: number;
  lat_min: number;
  lat_max: number;
}

export interface TaylorReadout {
  std: number;
  corr: number;
  theta_deg: number;
  rmsd?: number;
}

export interface PolarReadout {
  theta_rad: number;
  theta_deg: number;
  r: number;
}

export interface CameraState3D {
  elev_deg: number;
  azim_deg: number;
  distance: number;
  fov_deg: number;
  orthographic: boolean;
}

export interface HitTestResult {
  axes_id: number;
  projection: string;
  svg_x: number;
  svg_y: number;
  data_x: number;
  data_y: number;
  snapped: boolean;
  series_idx?: number;
  point_idx?: number;
  label?: string;
  distance_pt?: number;
  geo?: GeoCoord;
  taylor?: TaylorReadout;
  polar?: PolarReadout;
  camera_3d?: CameraState3D;
}

export interface SelectedPoint {
  axes_id: number;
  series_idx: number;
  point_idx: number;
  label?: string;
  x: number;
  y: number;
  geo?: GeoCoord;
}

export interface DataBounds {
  xmin: number;
  xmax: number;
  ymin: number;
  ymax: number;
}

export interface BrushSelection {
  axes_id: number | null;
  mode: "box" | "clear" | string;
  indices: number[];
  points: SelectedPoint[];
  data_bounds?: DataBounds;
  geo_bounds?: GeoBounds;
  linked_axes: number[];
}

export interface PatchUpdate {
  svg: string;
  patch_count: number;
  figure_width_pt: number;
  figure_height_pt: number;
}

export interface ViewportEvent {
  axes_id: number;
  xlim: [number, number];
  ylim: [number, number];
  lonlim?: [number, number];
  latlim?: [number, number];
  reset: boolean;
  svg: string;
}

export interface Orbit3DEvent {
  axes_id: number;
  camera: CameraState3D;
  reset: boolean;
  svg: string;
}

export interface DatashadeOptions {
  how?: "eq_hist" | "log" | "cbrt" | "linear" | "sqrt" | string;
  x_range?: [number, number];
  y_range?: [number, number];
  vmin?: number;
  vmax?: number;
  spread_px?: number;
  dynspread?: boolean;
  max_spread_px?: number;
  alpha?: number;
  min_alpha?: number;
}

export interface ImageDataLike {
  readonly data: Uint8ClampedArray;
  readonly width: number;
  readonly height: number;
}

export interface DatashadeResult {
  readonly rgba: Uint8ClampedArray;
  readonly width: number;
  readonly height: number;
  readonly colormap: string;
  toImageData(): ImageData | ImageDataLike;
}

export type EasingName = "linear" | "quadOut" | "cubicInOut" | "expOut" | "spring" | string;

export interface TransitionFrame {
  svg: string;
  progress: number;
  eased_progress: number;
  done: boolean;
  cancelled?: boolean;
  state: "running" | "completed" | "idle" | "cancelled" | string;
  figure_width_pt: number;
  figure_height_pt: number;
}

export interface TransitionOptions {
  durationMs?: number;
  easing?: EasingName;
  onFrame?: (frame: TransitionFrame) => void;
  onComplete?: (frame: TransitionFrame) => void;
  manual?: boolean;
}

export interface TransitionHandle {
  cancel(): void;
  step(elapsedMs: number): TransitionFrame;
  isActive(): boolean;
  readonly finished: Promise<TransitionFrame>;
}

export interface MarkHit {
  axes_id: number;
  series_index: number;
  series_label?: string;
  series_kind: string;
  point_index: number;
  data_x: number;
  data_y: number;
  screen_x: number;
  screen_y: number;
  distance_px: number;
  value?: number;
}

export interface MarkEventPayload {
  hit: MarkHit;
  axesId: number;
  seriesIndex: number;
  seriesLabel: string | null;
  seriesKind: string;
  pointIndex: number;
  x: number;
  y: number;
  screenX: number;
  screenY: number;
  distancePx: number;
  value: number | null;
  rawEvent: unknown;
}

export interface HoverOutEventPayload {
  previousHit: MarkHit;
  hit: null;
  axesId: number;
  seriesIndex: number;
  seriesLabel: string | null;
  seriesKind: string;
  pointIndex: number;
  x: number;
  y: number;
  screenX: number;
  screenY: number;
  rawEvent: unknown;
}

export interface MarkDragEventPayload {
  hit: MarkHit;
  axesId: number;
  seriesIndex: number;
  seriesLabel: string | null;
  seriesKind: string;
  pointIndex: number;
  startX: number;
  startY: number;
  x: number;
  y: number;
  dx: number;
  dy: number;
  screenX: number;
  screenY: number;
  rawEvent: unknown;
}

export interface BrushRectEventPayload {
  axesId: number | null;
  x0: number;
  x1: number;
  y0: number;
  y1: number;
  selection: BrushSelection;
  rawEvent: unknown;
}

export interface ControlUpdate {
  control_id: string;
  value: unknown;
  state: Record<string, unknown>;
  tier: string;
  touched_axes: number[];
  transitioning: boolean;
  svg: string;
  figure_width_pt: number;
  figure_height_pt: number;
  transition?: TransitionHandle;
}

export interface SetControlOptions {
  transitionMs?: number;
  easing?: EasingName;
  onFrame?: (frame: TransitionFrame) => void;
  onComplete?: (frame: TransitionFrame) => void;
  manual?: boolean;
}

export interface ControlEventPayload {
  controlId: string;
  value: unknown;
  state: Record<string, unknown>;
  tier?: string;
  touchedAxes?: number[];
  transitioning?: boolean;
  final: boolean;
  update?: ControlUpdate;
  rawEvent: unknown;
}

export interface PlotatoEventMap {
  click: MarkEventPayload;
  hover: MarkEventPayload;
  hoverOut: HoverOutEventPayload;
  dragStart: MarkDragEventPayload;
  drag: MarkDragEventPayload;
  dragEnd: MarkDragEventPayload;
  brush: BrushRectEventPayload;
  control: ControlEventPayload;
}

export type PlotatoEventName = keyof PlotatoEventMap;

export interface PlotatoCallbacks {
  onBrush?: (selection: BrushSelection) => void;
  onHover?: (hit: HitTestResult | null) => void;
  onClick?: (hit: HitTestResult | null) => void;
  onViewportChange?: (event: ViewportEvent | Orbit3DEvent) => void;
  onControl?: (event: ControlUpdate | Record<string, unknown>) => void;
}

export interface WasmFigureInstance {
  to_json(): string;
  layout_json(): string;
  render_svg(): string;
  render_embed_html(): string;
  render_interactive_html(): string;
  apply_patch(patch_json: string): string;
  apply_patch_detailed(patch_json: string): string;
  set_control_value?(
    control_id: string,
    value_json: string,
    transition_ms?: number | null,
    easing?: string | null
  ): string;
  get_control_state?(): string;
  begin_transition_spec?(target_spec_json: string, duration_ms: number, easing: string): void;
  begin_transition_patch?(patch_json: string, duration_ms: number, easing: string): void;
  step_transition?(elapsed_ms: number): string;
  cancel_transition?(): void;
  is_transitioning?(): boolean;
  screen_to_data?(axes_id: number, px: number, py: number): string;
  data_to_screen?(axes_id: number, x: number, y: number): string;
  hit_test_mark?(px: number, py: number, radius_px?: number | null): string;
  hit_test(x: number, y: number): string;
  hit_test_with_radius(x: number, y: number, max_dist_pt: number): string;
  hover(x: number, y: number): string;
  click(x: number, y: number): string;
  select_box(x0: number, y0: number, x1: number, y1: number): string;
  select_box_data(axes_id: number, xmin: number, xmax: number, ymin: number, ymax: number): string;
  clear_selection(): string;
  set_linked_brush(enabled: boolean): void;
  set_viewport(axes_id: number, x_min: number, x_max: number, y_min: number, y_max: number): string;
  zoom(axes_id: number, factor: number, cx: number, cy: number): string;
  pan(axes_id: number, dx: number, dy: number): string;
  reset_viewport(axes_id?: number | null): string;
  orbit_3d(axes_id: number, elev_deg: number, azim_deg: number, distance?: number | null): string;
  unproject_geo(axes_id: number, x: number, y: number): string;
  taylor_readout(axes_id: number, x: number, y: number): string;
  onBrush(callback?: ((selection: BrushSelection) => void) | null): void;
  onHover(callback?: ((hit: HitTestResult | null) => void) | null): void;
  onClick(callback?: ((hit: HitTestResult | null) => void) | null): void;
  onViewportChange(callback?: ((event: ViewportEvent | Orbit3DEvent) => void) | null): void;
  onControl?(callback?: ((event: ControlUpdate) => void) | null): void;
  free?(): void;
}

export interface WasmBindings {
  PlotatoFigure: new (spec_json: string) => WasmFigureInstance;
  datashade_scatter(
    xs: Float64Array,
    ys: Float64Array,
    width: number,
    height: number,
    colormap: string
  ): Uint8Array;
  datashade_scatter_with_options?(
    xs: Float64Array,
    ys: Float64Array,
    width: number,
    height: number,
    colormap: string,
    options_json: string
  ): Uint8Array;
  apply_patch_svg?(spec_json: string, patch_json: string): string;
  create_subplots_spec_json?(nrows: number, ncols: number): string;
  render_svg_from_json?(spec_json: string): string;
  render_embed_html_from_json?(spec_json: string): string;
  render_interactive_html_from_json?(spec_json: string): string;
  solve_layout_json?(spec_json: string): string;
  orbit_3d_svg?(spec_json: string, axes_id: number, elev_deg: number, azim_deg: number): string;
  default?: (input?: unknown) => Promise<unknown>;
}

export interface PlotatoMountOptions {
  /** Pre-loaded wasm-bindgen module bindings. If omitted, `@plotato/wasm` loads `../pkg/plotato_wasm.js`. */
  wasm?: WasmBindings;
  /** Render SVG directly (default) or mount Plotato's self-contained adaptive HTML embed fragment. */
  renderMode?: "svg" | "embed";
  /** Enable cross-panel linked brushing by default. */
  linkedBrush?: boolean;
  /** Attach pointer/wheel/brush DOM event listeners on the container (default true). */
  interactiveDom?: boolean;
  /** Optional default drag interaction mode for DOM pointer drags ("brush" or "pan"). */
  dragMode?: "brush" | "pan";
}

export interface ContainerLike {
  innerHTML: string;
  querySelector?: (selector: string) => unknown;
  addEventListener?: (type: string, listener: (ev: any) => void, options?: any) => void;
  removeEventListener?: (type: string, listener: (ev: any) => void, options?: any) => void;
  appendChild?: (node: unknown) => unknown;
  getBoundingClientRect?: () => { left: number; top: number; width: number; height: number };
}

export function datashadeToImageData(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number
): ImageData | ImageDataLike;

export function loadWasmBindings(modulePath?: string): Promise<WasmBindings>;

export class PlotatoCanvas {
  readonly container: ContainerLike;
  readonly bindings: WasmBindings;
  readonly figure: WasmFigureInstance;

  constructor(
    container: ContainerLike,
    spec: FigureSpecInput,
    bindings: WasmBindings,
    callbacks?: PlotatoCallbacks,
    options?: Omit<PlotatoMountOptions, "wasm">
  );

  render(): string;
  applyPatch(patch: JsonPatchOperation[] | string): PatchUpdate;
  patch(patch: JsonPatchOperation[] | string): PatchUpdate;
  setControlValue(controlId: string, value: unknown, options?: SetControlOptions): ControlUpdate;
  getControlState(): Record<string, unknown>;
  transitionTo(
    targetSpecOrPatch: FigureSpecInput | JsonPatchOperation[],
    options?: TransitionOptions
  ): TransitionHandle;
  stepTransition(elapsedMs: number): TransitionFrame;
  cancelTransition(): void;
  isTransitioning(): boolean;
  on<K extends PlotatoEventName>(
    eventName: K,
    handler: (event: PlotatoEventMap[K]) => void
  ): () => void;
  off<K extends PlotatoEventName>(
    eventName: K,
    handler?: (event: PlotatoEventMap[K]) => void
  ): void;
  screenToData(axesId: number, px: number, py: number): [number, number] | null;
  dataToScreen(axesId: number, x: number, y: number): [number, number] | null;
  hitTestMark(px: number, py: number, radiusPx?: number): MarkHit | null;
  datashadeScatter(
    xs: Float64Array | readonly number[],
    ys: Float64Array | readonly number[],
    width: number,
    height: number,
    colormap?: string,
    options?: DatashadeOptions
  ): DatashadeResult;
  blitDatashadeToCanvas(
    canvas: HTMLCanvasElement | { width: number; height: number; getContext(id: "2d"): any },
    xs: Float64Array | readonly number[],
    ys: Float64Array | readonly number[],
    colormap?: string,
    options?: DatashadeOptions
  ): DatashadeResult;
  hitTest(x: number, y: number, maxDistPt?: number): HitTestResult | null;
  hover(x: number, y: number): HitTestResult | null;
  click(x: number, y: number): HitTestResult | null;
  selectBox(x0: number, y0: number, x1: number, y1: number): BrushSelection;
  selectBoxData(
    axesId: number,
    xmin: number,
    xmax: number,
    ymin: number,
    ymax: number
  ): BrushSelection;
  clearSelection(): BrushSelection;
  setLinkedBrush(enabled: boolean): void;
  setViewport(
    axesId: number,
    xMin: number,
    xMax: number,
    yMin: number,
    yMax: number
  ): ViewportEvent;
  zoom(axesId: number, factor: number, cx: number, cy: number): ViewportEvent;
  pan(axesId: number, dx: number, dy: number): ViewportEvent;
  resetViewport(axesId?: number): ViewportEvent[];
  orbit3D(axesId: number, elevDeg: number, azimDeg: number, distance?: number): Orbit3DEvent;
  unprojectGeo(axesId: number, x: number, y: number): GeoCoord | null;
  taylorReadout(axesId: number, x: number, y: number): TaylorReadout | null;
  setCallbacks(callbacks: PlotatoCallbacks): void;
  getSpec(): Record<string, unknown>;
  getSpecJson(): string;
  getLayout(): Record<string, unknown>;
  getSvg(): string;
  renderEmbedHtml(): string;
  renderInteractiveHtml(): string;
  dispose(): void;
}

export function mountPlotato(
  container: Element | ContainerLike | string,
  spec: FigureSpecInput,
  callbacks?: PlotatoCallbacks,
  options?: PlotatoMountOptions
): Promise<PlotatoCanvas>;
