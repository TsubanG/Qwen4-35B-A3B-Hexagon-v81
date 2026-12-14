#include <jni.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <pthread.h>

typedef void (*q4_prefill_cb_t)(int done_toks, int total_toks, double elapsed_ms, double pp_s, void * ctx);
typedef void (*q4_chunk_cb_t)(const char * utf8, size_t len, void * ctx);
typedef void (*q4_timings_cb_t)(int prompt_n, double prompt_ms, double pp_s,
                                int pred_n, double pred_ms, double tg_s,
                                int think_toks, int stop_flags, void * ctx);

extern int qwen4_native_load(const char * q4hex_path, const char * ple_path,
                             const char * df2_path, const char * skel_dir, int n_draft);
extern void qwen4_native_unload(void);
extern void qwen4_native_abort(void);
extern int qwen4_native_generate(const char * const * roles, const char * const * contents, int n_msgs,
                                 float temp, float top_p, int top_k, float min_p,
                                 float presence_penalty, float frequency_penalty,
                                 float repeat_penalty, float dry_multiplier,
                                 int max_toks, int reasoning_budget,
                                 q4_prefill_cb_t on_prefill,
                                 q4_chunk_cb_t on_chunk, q4_timings_cb_t on_timings, void * ctx);

static volatile int g_watchdog_running = 0;

static long read_mem_available_kb(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 9999999L;
    char line[256];
    long val = 9999999L;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            sscanf(line + 13, "%ld", &val);
            break;
        }
    }
    fclose(f);
    return val;
}

static void *watchdog_thread(void *arg) {
    (void)arg;
    int low_streak = 0;
    while (g_watchdog_running) {
        long avail = read_mem_available_kb();
        if (avail < 450000L) {
            if (++low_streak >= 3) {
                fprintf(stderr, "[WATCHDOG] EMERGENCY EXIT: MemAvailable=%ld kB < 450000 kB (450 MB) for 3s\n", avail);
                fflush(stderr);
                qwen4_native_abort();
                qwen4_native_unload();
                usleep(200000);
                _exit(137);
            }
        } else {
            low_streak = 0;
        }
        sleep(1);
    }
    return NULL;
}

typedef struct {
    JNIEnv *  env;
    jobject   cb;
    jmethodID mid_prefill;
    jmethodID mid_delta;
    jmethodID mid_timings;
} jni_gen_ctx_t;

static void jni_prefill_cb(int done_toks, int total_toks, double elapsed_ms, double pp_s, void * vctx) {
    jni_gen_ctx_t * c = (jni_gen_ctx_t *) vctx;
    if (!c || !c->env || !c->cb || !c->mid_prefill) return;
    JNIEnv * env = c->env;
    (*env)->CallVoidMethod(env, c->cb, c->mid_prefill,
                           (jint)done_toks, (jint)total_toks, (jdouble)elapsed_ms, (jdouble)pp_s);
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
        qwen4_native_abort();
    }
}

// Emit raw UTF-8 bytes as jbyteArray (100% safe for 4-byte Emojis — avoids ART Modified-UTF-8 crash!)
static void jni_chunk_cb(const char * utf8, size_t len, void * vctx) {
    jni_gen_ctx_t * c = (jni_gen_ctx_t *) vctx;
    if (!c || !c->env || !c->cb || !c->mid_delta || len == 0) return;
    JNIEnv * env = c->env;
    jbyteArray arr = (*env)->NewByteArray(env, (jsize)len);
    if (!arr) return;
    (*env)->SetByteArrayRegion(env, arr, 0, (jsize)len, (const jbyte *)utf8);
    (*env)->CallVoidMethod(env, c->cb, c->mid_delta, arr);
    (*env)->DeleteLocalRef(env, arr);
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
        qwen4_native_abort();
    }
}

static void jni_timings_cb(int prompt_n, double prompt_ms, double pp_s,
                           int pred_n, double pred_ms, double tg_s,
                           int think_toks, int stop_flags, void * vctx) {
    (void)prompt_n; (void)prompt_ms; (void)pred_ms;
    jni_gen_ctx_t * c = (jni_gen_ctx_t *) vctx;
    if (!c || !c->env || !c->cb || !c->mid_timings) return;
    JNIEnv * env = c->env;
    (*env)->CallVoidMethod(env, c->cb, c->mid_timings,
                           (jdouble)tg_s, (jdouble)pp_s, (jint)pred_n,
                           (jint)think_toks, (jint)stop_flags);
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
    }
}

JNIEXPORT jint JNICALL
Java_com_qwen4_local_EngineService_nativeLoadEngine(
        JNIEnv *env, jclass clazz,
        jstring jQ4HexPath, jstring jPlePath, jstring jDf2Path,
        jstring jLibDir, jstring jLogPath, jint nDraft) {
    (void)clazz;
    const char *q4hex   = (*env)->GetStringUTFChars(env, jQ4HexPath, NULL);
    const char *ple     = (*env)->GetStringUTFChars(env, jPlePath, NULL);
    const char *df2     = jDf2Path ? (*env)->GetStringUTFChars(env, jDf2Path, NULL) : NULL;
    const char *libDir  = (*env)->GetStringUTFChars(env, jLibDir, NULL);
    const char *logPath = (*env)->GetStringUTFChars(env, jLogPath, NULL);

    int logFd = open(logPath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (logFd >= 0) {
        dup2(logFd, STDOUT_FILENO);
        dup2(logFd, STDERR_FILENO);
        close(logFd);
    }
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);

    fprintf(stderr, "[JNI] Loading bare-metal Hexagon v81 HMX engine (DIRECT JNI, ZERO HTTP, ZERO WebView)\n");
    fprintf(stderr, "[JNI] MemAvailable=%ld kB (OOM watchdog < 450000 kB / 450 MB, 3s streak)\n", read_mem_available_kb());
    fprintf(stderr, "[JNI] q4hex=%s\n[JNI] ple=%s\n[JNI] df2=%s\n[JNI] libDir=%s ndraft=%d\n",
            q4hex, ple, (df2 && df2[0]) ? df2 : "(disabled)", libDir, (int)nDraft);

    if (!g_watchdog_running) {
        g_watchdog_running = 1;
        pthread_t wd;
        if (pthread_create(&wd, NULL, watchdog_thread, NULL) == 0) {
            pthread_detach(wd);
        }
    }

    int rc = qwen4_native_load(q4hex, ple, (df2 && df2[0]) ? df2 : NULL, libDir, (int)nDraft);
    fprintf(stderr, "[JNI] qwen4_native_load rc=%d\n", rc);

    (*env)->ReleaseStringUTFChars(env, jQ4HexPath, q4hex);
    (*env)->ReleaseStringUTFChars(env, jPlePath, ple);
    if (df2) (*env)->ReleaseStringUTFChars(env, jDf2Path, df2);
    (*env)->ReleaseStringUTFChars(env, jLibDir, libDir);
    (*env)->ReleaseStringUTFChars(env, jLogPath, logPath);
    return (jint)rc;
}

JNIEXPORT void JNICALL
Java_com_qwen4_local_EngineService_nativeUnloadEngine(JNIEnv *env, jclass clazz) {
    (void)env; (void)clazz;
    g_watchdog_running = 0;
    qwen4_native_unload();
    fprintf(stderr, "[JNI] After unload MemAvailable=%ld kB\n", read_mem_available_kb());
}

JNIEXPORT void JNICALL
Java_com_qwen4_local_EngineService_nativeAbortGeneration(JNIEnv *env, jclass clazz) {
    (void)env; (void)clazz;
    qwen4_native_abort();
}

JNIEXPORT jint JNICALL
Java_com_qwen4_local_EngineService_nativeGenerate(
        JNIEnv *env, jclass clazz,
        jobjectArray jRoles, jobjectArray jContents,
        jfloat temp, jfloat topP, jint topK, jfloat minP,
        jfloat presencePenalty, jfloat frequencyPenalty,
        jfloat repeatPenalty, jfloat dryMultiplier,
        jint maxToks, jint reasoningBudget,
        jobject jCallback) {
    (void)clazz;
    int n = (jRoles && jContents) ? (int)(*env)->GetArrayLength(env, jRoles) : 0;
    if (n <= 0 || !jCallback) return -1;

    // Extract standard UTF-8 byte arrays (each item is byte[] encoded via UTF-8 in Java so emojis pass losslessly!)
    char ** roles    = (char **) calloc((size_t)n, sizeof(char *));
    char ** contents = (char **) calloc((size_t)n, sizeof(char *));
    for (int i = 0; i < n; ++i) {
        jbyteArray rba = (jbyteArray)(*env)->GetObjectArrayElement(env, jRoles, i);
        jbyteArray cba = (jbyteArray)(*env)->GetObjectArrayElement(env, jContents, i);
        if (rba) {
            jsize rl = (*env)->GetArrayLength(env, rba);
            roles[i] = (char *) malloc((size_t)rl + 1);
            if (rl > 0) (*env)->GetByteArrayRegion(env, rba, 0, rl, (jbyte *)roles[i]);
            roles[i][rl] = '\0';
            (*env)->DeleteLocalRef(env, rba);
        }
        if (cba) {
            jsize cl = (*env)->GetArrayLength(env, cba);
            contents[i] = (char *) malloc((size_t)cl + 1);
            if (cl > 0) (*env)->GetByteArrayRegion(env, cba, 0, cl, (jbyte *)contents[i]);
            contents[i][cl] = '\0';
            (*env)->DeleteLocalRef(env, cba);
        }
    }

    jclass cbCls = (*env)->GetObjectClass(env, jCallback);
    jni_gen_ctx_t ctx;
    ctx.env         = env;
    ctx.cb          = jCallback;
    ctx.mid_prefill = (*env)->GetMethodID(env, cbCls, "onPrefill", "(IIDD)V");
    ctx.mid_delta   = (*env)->GetMethodID(env, cbCls, "onDeltaBytes", "([B)V");
    ctx.mid_timings = (*env)->GetMethodID(env, cbCls, "onTimings", "(DDIII)V");

    int rc = qwen4_native_generate(
            (const char * const *)roles, (const char * const *)contents, n,
            (float)temp, (float)topP, (int)topK, (float)minP,
            (float)presencePenalty, (float)frequencyPenalty,
            (float)repeatPenalty, (float)dryMultiplier,
            (int)maxToks, (int)reasoningBudget,
            jni_prefill_cb, jni_chunk_cb, jni_timings_cb, &ctx);

    (*env)->DeleteLocalRef(env, cbCls);
    for (int i = 0; i < n; ++i) {
        free(roles[i]);
        free(contents[i]);
    }
    free(roles);
    free(contents);
    return (jint)rc;
}
