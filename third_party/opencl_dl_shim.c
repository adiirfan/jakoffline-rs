/*
 * Dynamic dlopen("libOpenCL.so") shim for Android universal APKs.
 * Exports the ~36 OpenCL C entry points used by ggml-opencl without adding
 * DT_NEEDED: libOpenCL.so (so non-Qualcomm / Mali / Emulator Android devices
 * never crash with UnsatisfiedLinkError, while Snapdragon Adreno devices get
 * direct zero-ICD OpenCL GPU access!).
 */
#define CL_TARGET_OPENCL_VERSION 300
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include <CL/cl.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>

static void *g_ocl_lib = NULL;
static pthread_once_t g_ocl_once = PTHREAD_ONCE_INIT;

static void ocl_init_once(void) {
    const char *candidates[] = {
        "libOpenCL.so",
        "libOpenCL.so.1",
        "/vendor/lib64/libOpenCL.so",
        "/system/vendor/lib64/libOpenCL.so",
        "/vendor/lib64/egl/libGLES_mali.so",
        NULL
    };
    for (int i = 0; candidates[i]; ++i) {
        g_ocl_lib = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
        if (g_ocl_lib) {
            if (dlsym(g_ocl_lib, "clGetPlatformIDs")) {
                return;
            }
            dlclose(g_ocl_lib);
            g_ocl_lib = NULL;
        }
    }
}

static void *ocl_sym(const char *name) {
    pthread_once(&g_ocl_once, ocl_init_once);
    return g_ocl_lib ? dlsym(g_ocl_lib, name) : NULL;
}

#define FWD_ERR(ret_type, err_val, fn, params, args) \
    ret_type fn params { \
        typedef ret_type (*pfn) params; \
        static pfn _ocl_pfn = NULL; \
        if (!_ocl_pfn) _ocl_pfn = (pfn)ocl_sym(#fn); \
        if (!_ocl_pfn) return (err_val); \
        return _ocl_pfn args; \
    }

#define FWD_PTR(ret_type, fn, params, args, err_out) \
    ret_type fn params { \
        typedef ret_type (*pfn) params; \
        static pfn _ocl_pfn = NULL; \
        if (!_ocl_pfn) _ocl_pfn = (pfn)ocl_sym(#fn); \
        if (!_ocl_pfn) { if (err_out) *(err_out) = CL_INVALID_OPERATION; return NULL; } \
        return _ocl_pfn args; \
    }

FWD_ERR(cl_int, -1001, clGetPlatformIDs,
        (cl_uint n, cl_platform_id *p, cl_uint *num), (n, p, num))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clGetPlatformInfo,
        (cl_platform_id p, cl_platform_info pn, size_t sz, void *val, size_t *ret), (p, pn, sz, val, ret))
FWD_ERR(cl_int, CL_DEVICE_NOT_FOUND, clGetDeviceIDs,
        (cl_platform_id p, cl_device_type dt, cl_uint n, cl_device_id *d, cl_uint *num), (p, dt, n, d, num))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clGetDeviceInfo,
        (cl_device_id d, cl_device_info pn, size_t sz, void *val, size_t *ret), (d, pn, sz, val, ret))

FWD_PTR(cl_context, clCreateContext,
        (const cl_context_properties *props, cl_uint nd, const cl_device_id *devs,
         void (CL_CALLBACK *cb)(const char *, const void *, size_t, void *), void *ud, cl_int *err),
        (props, nd, devs, cb, ud, err), err)
FWD_ERR(cl_int, CL_INVALID_OPERATION, clReleaseContext, (cl_context c), (c))

FWD_PTR(cl_command_queue, clCreateCommandQueue,
        (cl_context c, cl_device_id d, cl_command_queue_properties props, cl_int *err),
        (c, d, props, err), err)
FWD_PTR(cl_command_queue, clCreateCommandQueueWithProperties,
        (cl_context c, cl_device_id d, const cl_queue_properties *props, cl_int *err),
        (c, d, props, err), err)
FWD_ERR(cl_int, CL_INVALID_OPERATION, clReleaseCommandQueue, (cl_command_queue q), (q))

FWD_PTR(cl_mem, clCreateBuffer,
        (cl_context c, cl_mem_flags f, size_t sz, void *hp, cl_int *err),
        (c, f, sz, hp, err), err)
FWD_PTR(cl_mem, clCreateBufferWithProperties,
        (cl_context c, const cl_mem_properties *props, cl_mem_flags f, size_t sz, void *hp, cl_int *err),
        (c, props, f, sz, hp, err), err)
FWD_PTR(cl_mem, clCreateSubBuffer,
        (cl_mem b, cl_mem_flags f, cl_buffer_create_type t, const void *info, cl_int *err),
        (b, f, t, info, err), err)
FWD_PTR(cl_mem, clCreateImage,
        (cl_context c, cl_mem_flags f, const cl_image_format *fmt, const cl_image_desc *desc, void *hp, cl_int *err),
        (c, f, fmt, desc, hp, err), err)
FWD_ERR(cl_int, CL_INVALID_OPERATION, clReleaseMemObject, (cl_mem m), (m))

FWD_PTR(cl_program, clCreateProgramWithSource,
        (cl_context c, cl_uint cnt, const char **s, const size_t *l, cl_int *err),
        (c, cnt, s, l, err), err)
FWD_PTR(cl_program, clCreateProgramWithBinary,
        (cl_context c, cl_uint nd, const cl_device_id *dl, const size_t *l, const unsigned char **b, cl_int *bs, cl_int *err),
        (c, nd, dl, l, b, bs, err), err)
FWD_ERR(cl_int, CL_INVALID_OPERATION, clBuildProgram,
        (cl_program p, cl_uint nd, const cl_device_id *dl, const char *opts,
         void (CL_CALLBACK *cb)(cl_program, void *), void *ud),
        (p, nd, dl, opts, cb, ud))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clGetProgramInfo,
        (cl_program p, cl_program_info pn, size_t sz, void *val, size_t *ret), (p, pn, sz, val, ret))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clGetProgramBuildInfo,
        (cl_program p, cl_device_id d, cl_program_build_info pn, size_t sz, void *val, size_t *ret), (p, d, pn, sz, val, ret))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clReleaseProgram, (cl_program p), (p))

FWD_PTR(cl_kernel, clCreateKernel,
        (cl_program p, const char *name, cl_int *err), (p, name, err), err)
FWD_ERR(cl_int, CL_INVALID_OPERATION, clReleaseKernel, (cl_kernel k), (k))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clSetKernelArg,
        (cl_kernel k, cl_uint idx, size_t sz, const void *val), (k, idx, sz, val))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clGetKernelInfo,
        (cl_kernel k, cl_kernel_info pn, size_t sz, void *val, size_t *ret), (k, pn, sz, val, ret))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clGetKernelWorkGroupInfo,
        (cl_kernel k, cl_device_id d, cl_kernel_work_group_info pn, size_t sz, void *val, size_t *ret), (k, d, pn, sz, val, ret))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clGetKernelSubGroupInfo,
        (cl_kernel k, cl_device_id d, cl_kernel_sub_group_info pn, size_t isz, const void *iv, size_t sz, void *val, size_t *ret),
        (k, d, pn, isz, iv, sz, val, ret))

FWD_ERR(cl_int, CL_INVALID_OPERATION, clEnqueueNDRangeKernel,
        (cl_command_queue q, cl_kernel k, cl_uint wd, const size_t *go, const size_t *gs, const size_t *ls,
         cl_uint nw, const cl_event *wl, cl_event *ev),
        (q, k, wd, go, gs, ls, nw, wl, ev))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clEnqueueReadBuffer,
        (cl_command_queue q, cl_mem b, cl_bool blk, size_t off, size_t sz, void *ptr, cl_uint nw, const cl_event *wl, cl_event *ev),
        (q, b, blk, off, sz, ptr, nw, wl, ev))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clEnqueueWriteBuffer,
        (cl_command_queue q, cl_mem b, cl_bool blk, size_t off, size_t sz, const void *ptr, cl_uint nw, const cl_event *wl, cl_event *ev),
        (q, b, blk, off, sz, ptr, nw, wl, ev))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clEnqueueCopyBuffer,
        (cl_command_queue q, cl_mem src, cl_mem dst, size_t so, size_t doff, size_t sz, cl_uint nw, const cl_event *wl, cl_event *ev),
        (q, src, dst, so, doff, sz, nw, wl, ev))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clEnqueueFillBuffer,
        (cl_command_queue q, cl_mem b, const void *pat, size_t psz, size_t off, size_t sz, cl_uint nw, const cl_event *wl, cl_event *ev),
        (q, b, pat, psz, off, sz, nw, wl, ev))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clEnqueueBarrierWithWaitList,
        (cl_command_queue q, cl_uint nw, const cl_event *wl, cl_event *ev), (q, nw, wl, ev))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clEnqueueMarkerWithWaitList,
        (cl_command_queue q, cl_uint nw, const cl_event *wl, cl_event *ev), (q, nw, wl, ev))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clFlush, (cl_command_queue q), (q))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clFinish, (cl_command_queue q), (q))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clWaitForEvents, (cl_uint n, const cl_event *el), (n, el))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clReleaseEvent, (cl_event e), (e))
FWD_ERR(cl_int, CL_INVALID_OPERATION, clGetEventProfilingInfo,
        (cl_event e, cl_profiling_info pn, size_t sz, void *val, size_t *ret), (e, pn, sz, val, ret))
