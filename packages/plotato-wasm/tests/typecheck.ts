import {
  PlotatoCanvas,
  datashadeToImageData,
  mountPlotato,
  type BrushRectEventPayload,
  type BrushSelection,
  type ControlEventPayload,
  type ControlUpdate,
  type DatashadeOptions,
  type HitTestResult,
  type HoverOutEventPayload,
  type JsonPatchOperation,
  type MarkDragEventPayload,
  type MarkEventPayload,
  type MarkHit,
  type Orbit3DEvent,
  type PlotatoCallbacks,
  type TransitionFrame,
  type TransitionHandle,
  type ViewportEvent,
  type WasmBindings,
} from "../src/index.js";

export async function verifyTypes(container: HTMLElement, wasm: WasmBindings): Promise<void> {
  const callbacks: PlotatoCallbacks = {
    onBrush: (selection: BrushSelection) => {
      const _ids: number[] = selection.indices;
      void _ids;
    },
    onHover: (hit: HitTestResult | null) => {
      if (hit?.geo) {
        const _lat: number = hit.geo.lat;
        void _lat;
      }
      if (hit?.taylor) {
        const _r: number = hit.taylor.corr;
        void _r;
      }
    },
    onClick: (hit: HitTestResult | null) => {
      void hit?.point_idx;
    },
    onViewportChange: (ev: ViewportEvent | Orbit3DEvent) => {
      void ev.axes_id;
    },
  };

  const canvas: PlotatoCanvas = await mountPlotato(
    container,
    { suptitle: "Typed Demo" },
    callbacks,
    { wasm, linkedBrush: true, renderMode: "svg" }
  );

  const patch: JsonPatchOperation[] = [
    { op: "replace", path: "/suptitle", value: "Updated" },
    { op: "add", path: "/axes/0/series/0/x/-", value: 4.0 },
    { op: "remove", path: "/axes/0/series/0/x/0" },
  ];
  const update = canvas.applyPatch(patch);
  const _svg: string = update.svg;
  void _svg;

  const dsOpts: DatashadeOptions = { how: "log", spread_px: 1, alpha: 0.9 };
  const ds = canvas.datashadeScatter([0, 1], [1, 2], 64, 64, "viridis", dsOpts);
  const img = datashadeToImageData(ds.rgba, 64, 64);
  void img.width;

  const hit = canvas.hitTest(100, 100);
  void hit?.snapped;
  const sel = canvas.selectBox(10, 10, 200, 200);
  void sel.linked_axes;
  const geo = canvas.unprojectGeo(0, 100, 100);
  void geo?.lon;
  const taylor = canvas.taylorReadout(0, 100, 100);
  void taylor?.std;
  const orbit = canvas.orbit3D(0, 30, -45, 2.8);
  void orbit.camera.elev_deg;

  const handle: TransitionHandle = canvas.transitionTo(patch, {
    durationMs: 300,
    easing: "spring",
    onFrame: (frame: TransitionFrame) => {
      void frame.progress;
    },
    onComplete: (frame: TransitionFrame) => {
      void frame.done;
    },
  });
  const stepped: TransitionFrame = canvas.stepTransition(150);
  void stepped.state;
  const _active: boolean = canvas.isTransitioning();
  void _active;
  handle.cancel();
  await handle.finished;

  const mark: MarkHit | null = canvas.hitTestMark(120, 140, 12);
  void mark?.series_kind;
  const dataCoords: [number, number] | null = canvas.screenToData(0, 120, 140);
  void dataCoords;
  const screenCoords: [number, number] | null = canvas.dataToScreen(0, 1.0, 2.0);
  void screenCoords;

  const unsubClick = canvas.on("click", (ev: MarkEventPayload) => {
    void ev.seriesKind;
  });
  const unsubHoverOut = canvas.on("hoverOut", (ev: HoverOutEventPayload) => {
    void ev.previousHit.point_index;
  });
  const unsubDrag = canvas.on("drag", (ev: MarkDragEventPayload) => {
    canvas.patch([{ op: "replace", path: "/suptitle", value: `${ev.dx},${ev.dy}` }]);
  });
  const unsubBrush = canvas.on("brush", (ev: BrushRectEventPayload) => {
    void ev.x0;
  });
  const unsubControl = canvas.on("control", (ev: ControlEventPayload) => {
    void ev.controlId;
    void ev.state;
  });
  const ctrlUpdate: ControlUpdate = canvas.setControlValue("t", 2.5, {
    transitionMs: 250,
    easing: "quadOut",
    manual: true,
  });
  void ctrlUpdate.tier;
  const ctrlState: Record<string, unknown> = canvas.getControlState();
  void ctrlState;
  unsubClick();
  unsubHoverOut();
  unsubDrag();
  unsubBrush();
  unsubControl();
  canvas.off("hover");

  canvas.dispose();
}
