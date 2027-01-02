#pragma once
// Vulkan 1.3 device, memory, images, command submission and shader compiling
// for the renderer. Functions are resolved through SDL's Vulkan loader.
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

struct SDL_Window;
struct VmaAllocation_T;

#define SKATEIT_VK_INSTANCE_FUNCS(X)                                                            \
    X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties2)        \
    X(vkGetPhysicalDeviceFeatures2) X(vkGetPhysicalDeviceFormatProperties)                      \
    X(vkGetPhysicalDeviceMemoryProperties) X(vkGetPhysicalDeviceQueueFamilyProperties)          \
    X(vkEnumerateDeviceExtensionProperties) X(vkCreateDevice) X(vkGetDeviceProcAddr)

#define SKATEIT_VK_SURFACE_FUNCS(X)                                                             \
    X(vkGetPhysicalDeviceSurfaceSupportKHR) X(vkGetPhysicalDeviceSurfaceCapabilitiesKHR)        \
    X(vkGetPhysicalDeviceSurfaceFormatsKHR) X(vkGetPhysicalDeviceSurfacePresentModesKHR)

#define SKATEIT_VK_DEVICE_FUNCS(X)                                                              \
    X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkDeviceWaitIdle) X(vkQueueWaitIdle)               \
    X(vkQueueSubmit2) X(vkQueuePresentKHR) X(vkCreateSwapchainKHR) X(vkDestroySwapchainKHR)     \
    X(vkGetSwapchainImagesKHR) X(vkAcquireNextImageKHR) X(vkCreateSemaphore)                    \
    X(vkDestroySemaphore) X(vkWaitSemaphores) X(vkGetSemaphoreCounterValue)                     \
    X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkResetCommandPool)                        \
    X(vkAllocateCommandBuffers) X(vkBeginCommandBuffer) X(vkEndCommandBuffer)                   \
    X(vkCreateImageView) X(vkDestroyImageView) X(vkCreateSampler)                               \
    X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreatePipelineLayout)                  \
    X(vkCreateGraphicsPipelines) X(vkDestroyPipeline) X(vkCreatePipelineCache)                  \
    X(vkCreateDescriptorSetLayout) X(vkCreateDescriptorPool) X(vkResetDescriptorPool)           \
    X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) X(vkCreateQueryPool)                  \
    X(vkResetQueryPool) X(vkGetQueryPoolResults) X(vkCmdPipelineBarrier2)                       \
    X(vkCmdBeginRendering) X(vkCmdEndRendering) X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) \
    X(vkCmdBindVertexBuffers) X(vkCmdBindIndexBuffer) X(vkCmdPushConstants)                     \
    X(vkCmdSetViewport) X(vkCmdSetScissor) X(vkCmdSetCullMode) X(vkCmdSetPrimitiveTopology)     \
    X(vkCmdSetDepthTestEnable) X(vkCmdSetDepthWriteEnable) X(vkCmdSetDepthCompareOp)            \
    X(vkCmdDraw) X(vkCmdDrawIndexed) X(vkCmdClearAttachments) X(vkCmdCopyImage)                 \
    X(vkCmdResolveImage) X(vkCmdCopyBuffer) X(vkCmdCopyBufferToImage) X(vkCmdCopyImageToBuffer) \
    X(vkCmdWriteTimestamp2) X(vkCmdBeginQuery) X(vkCmdEndQuery)

namespace vk {

#define X(name) extern PFN_##name name;
SKATEIT_VK_INSTANCE_FUNCS(X)
SKATEIT_VK_SURFACE_FUNCS(X)
SKATEIT_VK_DEVICE_FUNCS(X)
#undef X

// ---- device ----
struct Queue {
    VkQueue q = VK_NULL_HANDLE;
    std::mutex* m = nullptr;  // the same one for both queues if the GPU has only one
};
extern VkInstance instance;
extern VkPhysicalDevice gpu;
extern VkDevice device;
extern VkSurfaceKHR surface;
extern uint32_t family;
extern Queue draw_queue, show_queue;
extern VkPhysicalDeviceLimits limits;
extern VkFormat depth_format;
extern VkSampleCountFlags sample_counts;  // usable for color and depth
extern bool has_logic_op, has_anisotropy;

// False: `error` says why, in words for the player.
bool create(SDL_Window* window, std::string& error);
void destroy();
// Whether this PC can run the renderer at all (no window needed); empty = yes.
std::string probe();
// Ends the program when the GPU was lost; other errors are only logged.
bool check(VkResult r, const char* what);

// ---- timeline of a queue's work ----
struct Timeline {
    VkSemaphore sem = VK_NULL_HANDLE;
    uint64_t next = 1;  // signalled by the next submission
    std::atomic<uint64_t> seen{0};
    void create();
    bool done(uint64_t v);
    bool wait(uint64_t v, uint64_t timeout_ns);  // false: timed out
};
extern Timeline drawn;  // the render thread's submissions

// ---- buffers and images ----
enum class Memory { Gpu, Upload, Readback };
struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VmaAllocation_T* mem = nullptr;
    uint8_t* map = nullptr;
    VkDeviceSize size = 0;
};
Buffer make_buffer(VkDeviceSize size, VkBufferUsageFlags usage, Memory where);
void free_buffer(Buffer& b);
void invalidate(const Buffer& b);  // before reading a Readback buffer

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VmaAllocation_T* mem = nullptr;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    uint32_t w = 0, h = 0, levels = 1;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
};
Image make_image(uint32_t w, uint32_t h, uint32_t levels, VkSampleCountFlagBits samples, VkFormat format, VkImageUsageFlags usage);
// Moves the image to a layout and orders its uses (also when the layout stays
// the same). `discard`: its contents are not needed anymore.
void transition(VkCommandBuffer c, Image& im, VkImageLayout to, bool discard = false);
uint64_t image_bytes(const Image& im);

// ---- recording (render thread) ----
// The commands being recorded; begun on first use after a submit().
VkCommandBuffer cmd();
// Commands that run before cmd() in the same submission: uploads of data that
// nothing recorded so far reads.
VkCommandBuffer setup_cmd();
uint64_t submit();             // returns the timeline value of the newest work
bool recording();
uint64_t batch();              // number of the submission being recorded
VkDescriptorSet make_set(VkDescriptorSetLayout layout);  // lives until the submission is done
// Destroyed once the GPU is done with everything recorded so far.
void retire(Image& im);
void retire(VkPipeline p);

// ---- shaders ----
// GLSL to SPIR-V; empty (and logged) on errors. Any thread.
std::vector<uint32_t> compile(VkShaderStageFlagBits stage, const std::string& source);
VkShaderModule make_module(const std::vector<uint32_t>& code);

}  // namespace vk

using namespace vk;
