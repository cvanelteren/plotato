files <- Sys.glob(paste0("*", SHLIB_EXT))
dest <- file.path(R_PACKAGE_DIR, paste0("libs", R_ARCH))
dir.create(dest, recursive = TRUE, showWarnings = FALSE)
file.copy(files, dest, overwrite = TRUE)

if (file.exists("symbols.rds")) {
  file.copy("symbols.rds", dest, overwrite = TRUE)
}

# Bundle relocatable libplotato_ffi when staged in src/lib (e.g. R-universe binary builds)
if (dir.exists("lib")) {
  bundled <- Sys.glob(file.path("lib", c("libplotato_ffi.so*", "libplotato_ffi*.dylib", "plotato_ffi.dll")))
  if (length(bundled) > 0L) {
    file.copy(bundled, dest, overwrite = TRUE)
  }
}
