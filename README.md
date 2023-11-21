# Render Scripts

This is repo for store **Render Scripts** used by **Jenkins** for decentralize render process on nodes (like straight forward invokeing on **Windows** / **Linux** machine) / containers (inside **K8S** pods)

## Configuration

Before start anything from this repo, you must install blender or use it as container in for e.g. **Jenkins**:

```groovy
pipeline {
[...]
    agent {
		kubernetes {
		    yaml """
apiVersion: v1
kind: Pod
metadata:
  name: jenkins-agent-blender-rendering
  namespace: default
spec:
  containers:
  - name: jenkins-agent-blender-rendering
    image: 00x097/blender:2.91
    command: ["/bin/bash", "-c"]
    args: ["sleep 999d"]
    tty: true
    volumeMounts:
    - mountPath: /home/blender-models
      name: blender-models
    - mountPath: /home/blender-renders
      name: blender-renders
  volumes:
  - name: blender-models
    persistentVolumeClaim:
      claimName: pvc-blender-models
  - name: blender-renders
    persistentVolumeClaim:
      claimName: pvc-blender-renders
            """
		}
	}
[...]
}
```

## Usage

For first, just display help doc with this command:

```bash
python ./render.py -h
```

It will show you every required parameter for start rendering process.

For run rendering process, just type following commands:

```bash
blender -b \
    ${BLENDER_MODELS_DIR}/${USER_ID}/${BLENDER_FILE_NAME} \
    --python ./render.py \
    --user-id ${USER_ID} \ 
    --render-path ${BLENDER_RENDERS_DIR}/${USER_ID}/${BLENDER_RENDER_NAME} \
    --callback-address ${BLENDER_RENDER_CALLBACK_ADDRESS_ENDPOINT} \
    --render-type ${BLENDER_RENDER_TYPE} \
    --render-device ${BLENDER_RENDER_DEVICE} \
    --transparent-background ${BLENDER_RENDER_TRANSPARENT_BACKGROUND} \
    --color-mode ${BLENDER_RENDER_COLOR_MODE} \
    --resolution-x ${BLENDER_RENDER_RESOLUTION_X} \
    --resolution-y ${BLENDER_RENDER_RESOLUTION_Y} \
    --custom-keyframe ${BLENDER_RENDER_CUSTOM_KEYFRAME} \
    --custom-camera ${BLENDER_RENDER_CUSTOM_CAMERA};
```
