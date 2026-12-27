import {
  PlotatoCanvas,
  datashadeToImageData,
  mountPlotato,
  type BrushSelection,
  type DatashadeOptions,
  type HitTestResult,
  type JsonPatchOperation,
  type Orbit3DEvent,
  type PlotatoCallbacks,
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

  canvas.dispose();
}
