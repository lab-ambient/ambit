#ifndef AMBIT_C_API_H
#define AMBIT_C_API_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Experimental ABI v1. All buffers returned by Ambit use ambit_string_free.
 * Set *error to NULL before calling. Return 0 on success, 1 on failure.
 * Caller owns input bytes for the duration of the call. No exceptions escape.
 * One handle may execute concurrently (serialized internally); freeing it while
 * any operation is in progress is forbidden. Handles must be non-null and live.
 */
typedef struct ambit_handle ambit_handle;
unsigned int ambit_abi_version(void);
int ambit_open(const char* package_directory, ambit_handle** output, char** error);
int ambit_infer(ambit_handle* handle, const char* request, size_t length, char** output, char** error);
void ambit_close(ambit_handle* handle);
void ambit_string_free(char* value);
#ifdef __cplusplus
}
#endif
#endif
