

## Notes:
 - use `--replace-workflow-config` if you use `--configfile config_patient7T.yml`
 - the `all_tracks` target rule doesn't depend on the dseg, transforms etc and can be used
to extract bundles based on lists of ANDed points. These are defined in the `bundles` dict. Use the View tab in mrtrix, and the coordinate can by copied to clipboard with the Copy button next to `Position` (not `voxel`). 

